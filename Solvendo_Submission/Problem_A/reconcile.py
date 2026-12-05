#!/usr/bin/env python3
"""Offline company reconciler.

usage: python reconcile.py register_a.csv register_b.csv matches.csv
Pipeline: normalise names -> candidate generation (exact core, char/word TF-IDF top-N,
family/date blocking) -> 26 pair features -> gradient-boosted classifier (model.pkl,
trained offline by train.py) -> keep pairs with p>=TH that are near-best for their A and B row.
"""
import argparse, os, pickle, sys, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import norm, cands, feats  # noqa: E402

TH, MARGIN_A, MARGIN_B = 0.30, 0.10, 0.30


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", file=sys.stderr, flush=True)


def select(ai, bi, p, th=TH, mga=MARGIN_A, mgb=MARGIN_B):
    df = pd.DataFrame({"a": ai, "b": bi, "p": p})
    ba = df.groupby("a")["p"].transform("max")
    bb = df.groupby("b")["p"].transform("max")
    keep = (df.p >= th) & (df.p >= ba - mga) & (df.p >= bb - mgb)
    return df[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("register_a"); ap.add_argument("register_b"); ap.add_argument("output")
    ap.add_argument("--model", default=os.path.join(HERE, "model.pkl"))
    args = ap.parse_args()
    t0 = time.perf_counter()
    a = norm.load(args.register_a); b = norm.load(args.register_b)
    log(f"loaded A={len(a):,} B={len(b):,} ({time.perf_counter()-t0:.1f}s)")
    ai, bi = cands.build_candidates(a, b, 10, 6, log=log)
    X = feats.build(a, b, ai, bi)
    with open(args.model, "rb") as f:
        model = pickle.load(f)
    p = model.predict_proba(X)[:, 1]
    sel = select(ai, bi, p)
    out = pd.DataFrame({"a": a["record_id"].to_numpy()[sel.a.to_numpy()],
                        "b": b["record_id"].to_numpy()[sel.b.to_numpy()]}).sort_values(["a", "b"])
    out.to_csv(args.output, index=False, header=False)
    log(f"wrote {len(out):,} pairs to {args.output}; total {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
