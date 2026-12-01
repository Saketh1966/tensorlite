.PHONY: test bench dev-backend dev-frontend build-frontend

test:
	pytest -v

bench:
	python benchmarks/run_benchmarks.py

dev-backend:
	uvicorn tensorlite.server:app --reload --port 8004

build-frontend:
	cd frontend && npm run build
