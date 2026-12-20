"""Score a feature store with a head (store -> CSV, seconds).

  python score.py --store store/ --out scores.csv [--head weights/head_rideable_v1]
"""
import argparse

import numpy as np

from embed import load_store
from head import Head
from rideable import DEFAULT_HEAD


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--head", default=str(DEFAULT_HEAD), help="head path without extension")
    ap.add_argument("--threshold", type=float)
    ap.add_argument("--name", default="rideable", help="column name for the score / decision")
    a = ap.parse_args()
    h = Head.load(a.head)
    thr = a.threshold if a.threshold is not None else h.threshold
    idx, cls = load_store(a.store)
    p = np.concatenate([h.predict(cls[s:s + 8192]) for s in range(0, len(cls), 8192)])
    out = idx[["key", "pid", "read_ok"]].copy()
    out[f"p_{a.name}"] = p.round(4)
    out[a.name] = (p >= thr) & (out.read_ok == 1)
    out.to_csv(a.out, index=False, encoding="utf-8-sig")
    print(f"{len(out)} scored, {a.name} {int(out[a.name].sum())} ({out[a.name].mean():.1%}) -> {a.out}")


if __name__ == "__main__":
    main()
