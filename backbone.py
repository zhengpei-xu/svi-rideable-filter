"""Panorama -> DINOv2 view embeddings, and image sources (folder or zip).

Every panorama becomes V perspective views (default 4 x 90 deg, pitch 0); each
view is embedded by a frozen DINOv2-base and its CLS token is kept, giving an
array [V, 768] per panorama. Heads (head.py) are trained on these arrays.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from views import DEFAULT_VIEWS, views

BACKBONE = "facebook/dinov2-base"
BACKBONE_REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"  # weights the released head was trained on
FOV, SIZE = 90.0, 224
IMG_EXT = (".jpg", ".jpeg", ".png")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def device():
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def preprocess(data: bytes) -> torch.Tensor:
    """Panorama bytes -> normalised tensor [V, 3, 224, 224]."""
    v = np.stack(views(data, DEFAULT_VIEWS, FOV, (SIZE, SIZE))).astype(np.float32) / 255
    return torch.from_numpy((v - MEAN) / STD).permute(0, 3, 1, 2)


class Backbone:
    def __init__(self, dev: str | None = None):
        from transformers import AutoModel

        self.device = dev or device()
        self.model = AutoModel.from_pretrained(BACKBONE, revision=BACKBONE_REVISION).to(self.device).eval()
        if self.device != "cpu":
            self.model = self.model.half()

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> np.ndarray:
        """x [B, V, 3, H, W] -> CLS embeddings float16 [B, V, 768]."""
        b, v = x.shape[:2]
        x = x.flatten(0, 1).to(self.device)
        x = x.half() if self.device != "cpu" else x
        cls = self.model(pixel_values=x).last_hidden_state[:, 0]
        return cls.float().cpu().numpy().reshape(b, v, -1).astype(np.float16)


class Source(Dataset):
    """Panoramas from a folder (recursive) or a zip archive, read in place.

    Yields (key, tensor, ok); key is the path relative to the folder or the
    member name in the zip. Unreadable images give ok=False and zeros.
    """

    def __init__(self, path: str | Path, prefix: str = "", keys: list[str] | None = None):
        self.path, self.zip_mode = str(path), str(path).lower().endswith(".zip")
        self._zip = None
        if keys is not None:
            self.keys = list(keys)
        elif self.zip_mode:
            with zipfile.ZipFile(self.path) as z:
                self.keys = [n for n in z.namelist() if n.startswith(prefix) and n.lower().endswith(IMG_EXT)]
        else:
            root = Path(path)
            self.keys = sorted(str(p.relative_to(root)) for p in root.rglob("*")
                               if p.suffix.lower() in IMG_EXT and str(p.relative_to(root)).startswith(prefix))

    def read(self, key: str) -> bytes:
        if self.zip_mode:
            if self._zip is None:
                self._zip = zipfile.ZipFile(self.path)
            return self._zip.read(key)
        return (Path(self.path) / key).read_bytes()

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        k = self.keys[i]
        try:
            return k, preprocess(self.read(k)), True
        except Exception:
            return k, torch.zeros(len(DEFAULT_VIEWS), 3, SIZE, SIZE), False

    def __getstate__(self):  # zip handles cannot be sent to worker processes
        return {**self.__dict__, "_zip": None}
