"""Cache view embeddings for a whole image set (a "feature store").

Reading and embedding images is the slow step (about 50 panoramas/s on an
Apple M-series GPU). Do it once; then scoring with any head, or training a new
head, takes seconds.

  python embed.py --source pack.zip --out store/ [--prefix a/b/] [--keys keys.txt]

Store layout:
  index.csv        row, key, pid, read_ok, shard   (row = position in the arrays)
  cls_00000.npy    float16 [n, 4, 768]  CLS token of each view
  spec.json        backbone, revision, views, fov, size
Shards are written every --shard panoramas and finished keys are skipped, so an
interrupted run resumes where it stopped.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from backbone import BACKBONE, BACKBONE_REVISION, FOV, SIZE, Backbone, Source
from views import DEFAULT_VIEWS


def load_store(store: str | Path) -> tuple[pd.DataFrame, np.ndarray]:
    """-> (index DataFrame, float16 array [n, V, 768]) in index order."""
    store = Path(store)
    idx = pd.read_csv(store / "index.csv")
    arr = np.concatenate([np.load(store / f"cls_{s:05d}.npy") for s in sorted(idx.shard.unique())])
    assert len(arr) == len(idx), "index and arrays disagree"
    return idx, arr


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="folder or .zip of equirectangular panoramas")
    ap.add_argument("--prefix", default="")
    ap.add_argument("--keys", help="text file with one key per line (subset of the source)")
    ap.add_argument("--out", required=True, help="store folder")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--shard", type=int, default=2048)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "spec.json").write_text(json.dumps({"backbone": BACKBONE, "revision": BACKBONE_REVISION,
                                               "views": DEFAULT_VIEWS, "fov": FOV, "size": SIZE}))
    keys = open(a.keys).read().split() if a.keys else None
    src = Source(a.source, a.prefix, keys)
    idx_path = out / "index.csv"
    done = set(pd.read_csv(idx_path).key) if idx_path.exists() else set()
    src.keys = [k for k in src.keys if k not in done]
    n_done, todo = len(done), len(src.keys)
    print(f"{n_done} cached, {todo} to go", flush=True)
    if not todo:
        return

    bb = Backbone()
    shard = len(list(out.glob("cls_*.npy")))
    buf_k, buf_ok, buf_c, n, t0 = [], [], [], 0, time.time()

    def flush():
        nonlocal shard, n_done, buf_k, buf_ok, buf_c
        if not buf_k:
            return
        np.save(out / f"cls_{shard:05d}.npy", np.concatenate(buf_c))
        pd.DataFrame({"row": range(n_done, n_done + len(buf_k)), "key": buf_k,
                      "pid": [Path(k).stem for k in buf_k], "read_ok": buf_ok, "shard": shard}
                     ).to_csv(idx_path, mode="a", header=not idx_path.exists(), index=False)
        n_done += len(buf_k)
        shard += 1
        buf_k, buf_ok, buf_c = [], [], []

    for ks, x, ok in DataLoader(src, batch_size=a.batch, num_workers=a.workers):
        buf_c.append(bb(x))
        buf_k += list(ks)
        buf_ok += [int(o) for o in ok]
        n += len(ks)
        if len(buf_k) >= a.shard:
            flush()
            r = n / (time.time() - t0)
            print(f"{n}/{todo}  {r:.1f} pano/s  eta {(todo - n) / r / 60:.1f} min", flush=True)
    flush()
    print(f"done {n} in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
