"""Score panoramas for the rideable scene in one go (images -> CSV).

  python rideable.py --source panos/ --out scores.csv
  python rideable.py --source pack.zip --prefix city/2024/ --out scores.csv

Python:
  from rideable import RideableFilter
  f = RideableFilter()
  p = f.score([open("pano.jpg", "rb").read()])   # p_rideable per image

To score the same images with several heads, or to train your own head,
cache the embeddings once with embed.py instead (see README).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from backbone import Backbone, Source, preprocess
from head import Head

DEFAULT_HEAD = Path(__file__).parent / "weights" / "head_rideable_v1"


class RideableFilter:
    def __init__(self, head: str | Path = DEFAULT_HEAD, device: str | None = None):
        self.head = Head.load(head)
        self.threshold = self.head.threshold
        self.backbone = Backbone(device)
        self.device = self.backbone.device

    def score_tensors(self, x: torch.Tensor) -> np.ndarray:
        return self.head.predict(self.backbone(x))

    def score(self, images: list[bytes]) -> np.ndarray:
        return self.score_tensors(torch.stack([preprocess(d) for d in images]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="folder or .zip of equirectangular panoramas")
    ap.add_argument("--prefix", default="", help="only images under this sub-folder / zip folder")
    ap.add_argument("--out", required=True, help="output CSV")
    ap.add_argument("--head", default=str(DEFAULT_HEAD), help="head path without extension")
    ap.add_argument("--threshold", type=float, help="override the head's threshold")
    ap.add_argument("--batch", type=int, default=16, help="panoramas per batch")
    ap.add_argument("--workers", type=int, default=4, help="image-decoding processes")
    a = ap.parse_args()

    import pandas as pd

    f = RideableFilter(a.head)
    thr = a.threshold if a.threshold is not None else f.threshold
    src = Source(a.source, a.prefix)
    print(f"{len(src)} panoramas, device {f.device}", flush=True)
    rows, t0 = [], time.time()
    for i, (ks, x, ok) in enumerate(DataLoader(src, batch_size=a.batch, num_workers=a.workers)):
        p = f.score_tensors(x)
        rows += [(k, Path(k).stem, int(o), round(float(q), 4)) for k, o, q in zip(ks, ok, p)]
        if i % 100 == 99:
            print(f"{len(rows)}/{len(src)}  {len(rows) / (time.time() - t0):.1f} pano/s", flush=True)
    df = pd.DataFrame(rows, columns=["key", "pid", "read_ok", "p_rideable"])
    df["rideable"] = (df.p_rideable >= thr) & (df.read_ok == 1)
    df.to_csv(a.out, index=False, encoding="utf-8-sig")
    print(f"{len(df)} scored, rideable {int(df.rideable.sum())} ({df.rideable.mean():.1%}) -> {a.out}")


if __name__ == "__main__":
    main()
