"""Rideable-scene filter for equirectangular street-view panoramas.

Decides whether a panorama was taken on a ground-level street a cyclist can
ride (yes: open street, street under a viaduct; no: elevated deck, tunnel,
courtyard / garage / off-street). It is a noise filter before pairing
panoramas with road segments; it says nothing about cycling facilities.

Model: frozen DINOv2-base (facebook/dinov2-base) on 4 perspective views
(90 deg FOV, yaw 0/90/180/270, pitch 0, 224 px); CLS tokens are pooled by
mean and max over views (rotation-invariant, 1536-d) and scored by a
standardised logistic-regression head stored as plain numpy arrays.

Python:
  f = RideableFilter("weights/head_rideable_v1.npz")
  p = f.score([open("pano.jpg", "rb").read()])      # array of p_rideable

Command line (folder or zip, nothing is extracted):
  python rideable.py --source panos/ --out scores.csv
  python rideable.py --source pack.zip --prefix some/folder/ --out scores.csv
"""
from __future__ import annotations

import argparse
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from views import DEFAULT_VIEWS, views

BACKBONE = "facebook/dinov2-base"
BACKBONE_REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"  # weights used in training
IMG_EXT = (".jpg", ".jpeg", ".png")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def _device():
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def preprocess(data: bytes) -> torch.Tensor:
    """Panorama bytes -> normalised tensor [V, 3, 224, 224]."""
    v = np.stack(views(data, DEFAULT_VIEWS, 90.0, (224, 224))).astype(np.float32) / 255
    return torch.from_numpy((v - MEAN) / STD).permute(0, 3, 1, 2)


class RideableFilter:
    def __init__(self, head="weights/head_rideable_v1.npz", device=None):
        h = np.load(head)
        self.mean, self.scale = h["mean"], h["scale"]
        self.coef, self.intercept = h["coef"], float(h["intercept"][0])
        card = Path(head).with_suffix(".json")
        self.threshold = json.loads(card.read_text())["threshold"] if card.exists() else 0.5
        from transformers import AutoModel

        self.device = device or _device()
        self.model = AutoModel.from_pretrained(BACKBONE, revision=BACKBONE_REVISION).to(self.device).eval()
        if self.device != "cpu":
            self.model = self.model.half()

    @torch.no_grad()
    def score_tensors(self, x: torch.Tensor) -> np.ndarray:
        """x: [B, V, 3, H, W] -> p_rideable [B]."""
        b, v = x.shape[:2]
        x = x.flatten(0, 1).to(self.device)
        x = x.half() if self.device != "cpu" else x
        cls = self.model(pixel_values=x).last_hidden_state[:, 0].float().cpu().numpy().reshape(b, v, -1)
        # features were cached as float16 during training; round the same way
        cls = cls.astype(np.float16).astype(np.float32)
        f = np.concatenate([cls.mean(1), cls.max(1)], 1)
        z = ((f - self.mean) / self.scale) @ self.coef + self.intercept
        return 1 / (1 + np.exp(-z))

    def score(self, images: list[bytes]) -> np.ndarray:
        return self.score_tensors(torch.stack([preprocess(d) for d in images]))


class _Source(Dataset):
    """Images from a folder or a zip archive (read lazily, worker-safe)."""

    def __init__(self, path, prefix=""):
        self.path, self.zip_mode = str(path), str(path).lower().endswith(".zip")
        self._zip = None
        if self.zip_mode:
            with zipfile.ZipFile(self.path) as z:
                self.keys = [n for n in z.namelist() if n.startswith(prefix) and n.lower().endswith(IMG_EXT)]
        else:
            root = Path(path)
            self.keys = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.suffix.lower() in IMG_EXT)

    def read(self, k):
        if self.zip_mode:
            if self._zip is None:
                self._zip = zipfile.ZipFile(self.path)
            return self._zip.read(k)
        return (Path(self.path) / k).read_bytes()

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        k = self.keys[i]
        try:
            return k, preprocess(self.read(k)), True
        except Exception:
            return k, torch.zeros(len(DEFAULT_VIEWS), 3, 224, 224), False

    def __getstate__(self):
        return {**self.__dict__, "_zip": None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="folder or .zip of equirectangular panoramas")
    ap.add_argument("--prefix", default="", help="only zip members under this folder")
    ap.add_argument("--out", required=True, help="output CSV")
    ap.add_argument("--head", default=str(Path(__file__).parent / "weights/head_rideable_v1.npz"))
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    import pandas as pd

    f = RideableFilter(a.head)
    src = _Source(a.source, a.prefix)
    print(f"{len(src)} panoramas, device {f.device}", flush=True)
    rows, t0 = [], time.time()
    for ks, x, ok in DataLoader(src, batch_size=a.batch, num_workers=a.workers):
        p = f.score_tensors(x)
        rows += [(k, Path(k).stem, int(o), round(float(q), 4)) for k, o, q in zip(ks, ok, p)]
        if len(rows) % (a.batch * 100) == 0:
            print(f"{len(rows)}/{len(src)}  {len(rows) / (time.time() - t0):.1f} pano/s", flush=True)
    df = pd.DataFrame(rows, columns=["key", "pid", "read_ok", "p_rideable"])
    df["rideable"] = (df.p_rideable >= f.threshold) & (df.read_ok == 1)
    df.to_csv(a.out, index=False, encoding="utf-8-sig")
    print(f"{len(df)} scored, rideable {int(df.rideable.sum())} ({df.rideable.mean():.1%})")


if __name__ == "__main__":
    main()
