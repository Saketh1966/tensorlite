"""FastAPI interactive playground backend for TensorLite."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from tensorlite import __version__
from tensorlite.data import DataLoader, TensorDataset, make_spirals
from tensorlite.gradcheck import gradcheck
from tensorlite.nn import CrossEntropyLoss, Linear, ReLU, Sequential, Tanh
from tensorlite.optim import SGD, Adam, Momentum
from tensorlite.serialize import train_model
from tensorlite.tensor import Tensor


class TrainPlaygroundRequest(BaseModel):
    optimizer: Literal["sgd", "momentum", "adam"] = "adam"
    activation: Literal["relu", "tanh"] = "tanh"
    hidden_dim: int = Field(default=32, ge=8, le=128)
    lr: float = Field(default=0.05, gt=0.0001, le=1.0)
    epochs: int = Field(default=40, ge=5, le=150)


def create_app() -> FastAPI:
    app = FastAPI(title="TensorLite Playground", version=__version__)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/v1/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "version": __version__, "backend": "pure_numpy"}

    @app.post("/api/v1/train")
    async def train_playground(body: TrainPlaygroundRequest) -> dict[str, Any]:
        x, y = make_spirals(n_per_class=60, classes=3, seed=42)
        loader = DataLoader(TensorDataset(x, y), batch_size=36, shuffle=True, seed=42)
        act1 = ReLU() if body.activation == "relu" else Tanh()
        act2 = ReLU() if body.activation == "relu" else Tanh()
        model = Sequential(
            Linear(2, body.hidden_dim, seed=1),
            act1,
            Linear(body.hidden_dim, body.hidden_dim, seed=2),
            act2,
            Linear(body.hidden_dim, 3, seed=3),
        )
        opt_cls = {"sgd": SGD, "momentum": Momentum, "adam": Adam}[body.optimizer]
        opt = opt_cls(model.parameters(), lr=body.lr)
        history = train_model(model, opt, CrossEntropyLoss(), loader, epochs=body.epochs)

        # Compute 24x24 decision boundary grid for interactive canvas rendering
        model.eval()
        grid_n = 24
        xs = np.linspace(-1.15, 1.15, grid_n)
        ys = np.linspace(-1.15, 1.15, grid_n)
        xx, yy = np.meshgrid(xs, ys)
        grid_pts = np.c_[xx.ravel(), yy.ravel()]
        logits = model(Tensor(grid_pts)).data
        preds = np.argmax(logits, axis=-1).reshape(grid_n, grid_n).tolist()

        return {
            "optimizer": body.optimizer,
            "activation": body.activation,
            "param_count": sum(p.size for p in model.parameters()),
            "history": history,
            "final_loss": history[-1]["loss"],
            "final_accuracy": history[-1]["accuracy"],
            "points": [{"x": round(float(pt[0]), 3), "y": round(float(pt[1]), 3), "label": int(lbl)} for pt, lbl in zip(x, y)],
            "boundary_grid": preds,
        }

    @app.get("/api/v1/gradcheck-demo")
    async def gradcheck_demo() -> dict[str, Any]:
        x = Tensor([[1.2, -0.7, 0.4], [0.5, 1.1, -0.9]], requires_grad=True)
        w = Tensor([[0.4, -0.3], [0.8, 0.2], [-0.5, 0.6]], requires_grad=True)
        b = Tensor([0.1, -0.2], requires_grad=True)
        res = gradcheck(lambda a, m, bias: (a @ m + bias).gelu(), (x, w, b))
        expr = (x @ w + b).gelu().sum()
        expr.backward()
        return {"gradcheck": res, "graph": expr.export_graph()}

    dist_dir = Path(__file__).resolve().parent.parent / "frontend" / "dist"
    if dist_dir.exists() and (dist_dir / "index.html").exists():
        assets_dir = dist_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

        @app.get("/{full_path:path}")
        async def serve_spa(full_path: str):
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="Not found")
            candidate = dist_dir / full_path
            if full_path and candidate.exists() and candidate.is_file():
                return FileResponse(str(candidate))
            return FileResponse(str(dist_dir / "index.html"))

    return app


app = create_app()
