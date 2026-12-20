"""Linear heads on pooled view embeddings, stored as plain numpy (.npz + .json).

Features: mean and max over the V views of the CLS tokens -> 1536-d. Pooling
over views makes the head independent of the panorama's yaw convention.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def pool(cls: np.ndarray) -> np.ndarray:
    """[N, V, D] view embeddings -> [N, 2D] mean+max features (float32)."""
    cls = np.asarray(cls, np.float32)
    return np.concatenate([cls.mean(1), cls.max(1)], 1)


class Head:
    """Standardised logistic regression: p = sigmoid(((f - mean) / scale) . coef + b)."""

    def __init__(self, mean, scale, coef, intercept, threshold=0.5, info=None):
        self.mean, self.scale = np.asarray(mean), np.asarray(scale)
        self.coef, self.intercept = np.asarray(coef).ravel(), float(np.ravel(intercept)[0])
        self.threshold, self.info = float(threshold), info or {}

    @classmethod
    def load(cls, path: str | Path) -> "Head":
        path = Path(path)
        a = np.load(path.with_suffix(".npz"))
        card = path.with_suffix(".json")
        info = json.loads(card.read_text()) if card.exists() else {}
        return cls(a["mean"], a["scale"], a["coef"], a["intercept"], info.get("threshold", 0.5), info)

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path.with_suffix(".npz"), mean=self.mean, scale=self.scale,
                 coef=self.coef, intercept=np.array([self.intercept]))
        path.with_suffix(".json").write_text(
            json.dumps({**self.info, "threshold": self.threshold}, indent=2, ensure_ascii=False))

    def predict(self, cls: np.ndarray) -> np.ndarray:
        """[N, V, D] view embeddings -> probability of the positive class [N]."""
        z = ((pool(cls) - self.mean) / self.scale) @ self.coef + self.intercept
        return 1 / (1 + np.exp(-z))
