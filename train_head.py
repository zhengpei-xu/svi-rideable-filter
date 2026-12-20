"""Train your own head on a feature store (any binary scene label).

The released rideable head was made this way. Reuse it for other questions
on the same panoramas (e.g. "is a cycle lane visible?", "perceived safe?")
by labelling a few hundred images and fitting a new head; no GPU needed.

  python train_head.py --store store/ --labels my_labels.csv --out weights/head_mytask \
      [--id-col pid] [--label-col label] [--group-col road]

labels CSV: one row per panorama, an id column matching the store's `pid`
(file stem) or `key`, and a 0/1 label column (1 = the class you keep).
Optional group column (e.g. road name): images of one group stay in the same
CV fold, which avoids optimistic scores from near-duplicate neighbours.

C (inverse regularisation) is chosen by 5-fold CV on ROC AUC; the final head
is refitted on all labels with class-balanced weights and saved as .npz + .json.
Needs scikit-learn (training only).
"""
import argparse
import datetime as dt

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from embed import load_store
from head import Head, pool

C_GRID = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)


def fit(X, y, C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000)).fit(X, y)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True, help="head path without extension")
    ap.add_argument("--id-col", default="pid", help="column matching the store's pid (or key)")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--group-col")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--C", type=float, help="skip the search and use this C")
    a = ap.parse_args()

    idx, cls = load_store(a.store)
    lab = pd.read_csv(a.labels, encoding="utf-8-sig")
    on = "key" if a.id_col == "key" else "pid"
    lab = lab.rename(columns={a.id_col: on}).drop_duplicates(on)
    m = idx[idx.read_ok == 1].merge(lab, on=on, how="inner")
    if len(m) < len(lab):
        print(f"warning: {len(lab) - len(m)} labelled images not found (or unreadable) in the store")
    X, y = pool(cls[m.row.values]), m[a.label_col].astype(int).values
    print(f"{len(y)} labelled panoramas: {y.sum()} positive, {len(y) - y.sum()} negative")

    if a.group_col:
        folds = list(GroupKFold(5).split(X, y, m[a.group_col].astype(str)))
    else:
        folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y))

    def cv(C):
        p = np.zeros(len(y))
        for tr, te in folds:
            p[te] = fit(X[tr], y[tr], C).predict_proba(X[te])[:, 1]
        return p

    grid = [a.C] if a.C else C_GRID
    res = {C: cv(C) for C in grid}
    aucs = {C: roc_auc_score(y, p) for C, p in res.items()}
    for C in grid:
        print(f"  C={C:<6} CV AUC {aucs[C]:.3f}")
    C = max(aucs, key=aucs.get)
    p = res[C]
    keep = p >= a.threshold
    stats = {"n": int(len(y)), "positive": int(y.sum()), "C": C, "cv_auc": round(aucs[C], 4),
             "negatives_removed": round(float((~keep[y == 0]).mean()), 4),
             "positives_lost": round(float((~keep[y == 1]).mean()), 4),
             "folds": "grouped by " + a.group_col if a.group_col else "stratified"}
    print(f"chosen C={C}: at threshold {a.threshold}, CV removes {stats['negatives_removed']:.1%} of negatives "
          f"and loses {stats['positives_lost']:.1%} of positives")

    model = fit(X, y, C)
    sc, lr = model[0], model[-1]
    info = {"features": "mean+max over views of DINOv2-base CLS", "trained": dt.date.today().isoformat(),
            "labels": a.labels, "cv": stats}
    Head(sc.mean_, sc.scale_, lr.coef_[0], lr.intercept_, a.threshold, info).save(a.out)
    print(f"saved {a.out}.npz / .json")


if __name__ == "__main__":
    main()
