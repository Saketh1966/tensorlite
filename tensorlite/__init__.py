"""TensorLite: Pure-NumPy deep learning framework."""

from tensorlite.data import DataLoader, Dataset, TensorDataset
from tensorlite.gradcheck import gradcheck
from tensorlite.nn import (
    BatchNorm1d,
    BatchNorm2d,
    BCEWithLogitsLoss,
    Conv2d,
    CrossEntropyLoss,
    Flatten,
    GELU,
    LeakyReLU,
    Linear,
    MaxPool2d,
    Module,
    MSELoss,
    ReLU,
    Sequential,
    Sigmoid,
    Softmax,
    Tanh,
)
from tensorlite.optim import SGD, Adam, Momentum, Optimizer
from tensorlite.serialize import load_model, save_model, train_model
from tensorlite.tensor import Tensor

__version__ = "0.1.0"

__all__ = [
    "Adam",
    "BatchNorm1d",
    "BatchNorm2d",
    "BCEWithLogitsLoss",
    "Conv2d",
    "CrossEntropyLoss",
    "DataLoader",
    "Dataset",
    "Flatten",
    "GELU",
    "LeakyReLU",
    "Linear",
    "MaxPool2d",
    "Module",
    "Momentum",
    "MSELoss",
    "Optimizer",
    "ReLU",
    "SGD",
    "Sequential",
    "Sigmoid",
    "Softmax",
    "Tanh",
    "Tensor",
    "TensorDataset",
    "gradcheck",
    "load_model",
    "save_model",
    "train_model",
]
