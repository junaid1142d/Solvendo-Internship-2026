#!/usr/bin/env python3
"""Offline training of model.pkl from the supplied sample key (NOT needed at run time).

usage: python train.py register_a.csv register_b.csv sample_key.csv [--cv]
Labels: for every A row listed in the key, a candidate pair is positive iff it is in the key,
otherwise negative (the key lists all correct matches for those rows).
--cv prints 5-fold cross-validation (grouped by A row) F1 on the sampled rows.
"""
import argparse, pickle, os, sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.model_selection import GroupKFold
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import norm, cands, feats, reconcile

mk = lambda: H(max_iter=300, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=20,
               l2_regularization=1.0, random_state=0)

ap = argparse.ArgumentParser()
ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("key"); ap.add_argument("--cv", action="store_true")
ap.add_argument("--out", default=os.path.join(HERE, "model.pkl"))
args = ap.parse_args()
a = norm.load(args.a); b = norm.load(args.b)
ai, bi = cands.build_candidates(a, b, 10, 6)
X = feats.build(a, b, ai, bi)
k = pd.read_csv(args.key, dtype=str, keep_default_na=False)
am = {v: i for i, v in enumerate(a.record_id)}; bm = {v: i for i, v in enumerate(b.record_id)}
truth = {(am[x], bm[y]) for x, y in zip(k.a_record_id, k.b_record_id) if y}
sampled = np.zeros(len(a), bool); sampled[[am[x] for x in k.a_record_id]] = True
lab = np.fromiter(((int(i), int(j)) in truth for i, j in zip(ai, bi)), dtype=int, count=len(ai))
idx = np.flatnonzero(sampled[ai])
print(f"train rows={len(idx)} positives={lab[idx].sum()} key pairs={len(truth)} "
      f"candidate recall={lab.sum()/len(truth):.4f}")
if args.cv:
    p = np.zeros(len(ai))
    for tr, te in GroupKFold(5).split(idx, lab[idx], ai[idx]):
        p[idx[te]] = mk().fit(X[idx[tr]], lab[idx[tr]]).predict_proba(X[idx[te]])[:, 1]
    sel = reconcile.select(ai[idx], bi[idx], p[idx])
    # competition on B side must use all candidates for out-of-fold rows only; approximate with sampled rows
    hit = sum((int(i), int(j)) in truth for i, j in zip(sel.a, sel.b))
    P = hit / len(sel); R = hit / len(truth)
    print(f"CV precision={P:.4f} recall={R:.4f} F1={2*P*R/(P+R):.4f} (pairs={len(sel)})")
model = mk().fit(X[idx], lab[idx])
pickle.dump(model, open(args.out, "wb"))
print("saved", args.out)
