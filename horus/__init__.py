"""Horus: a foundation model for MRI at any grain and any scale."""
from .io import load
from .model import Horus

__all__ = ["Horus", "load"]
