#!/usr/bin/env python3
"""Correct scorer for sample_key.csv.  usage: python evaluate.py matches.csv sample_key.csv
The key covers only a SAMPLE of A rows (all of their true matches, plus rows with an empty b_record_id = no match).
Only predictions for those A rows can be judged; everything else is unjudged, not wrong."""
import sys, pandas as pd
m = pd.read_csv(sys.argv[1], header=None, names=["a", "b"], dtype=str)
k = pd.read_csv(sys.argv[2], dtype=str, keep_default_na=False)
rows = set(k.a_record_id)
truth = set(zip(k.a_record_id[k.b_record_id != ""], k.b_record_id[k.b_record_id != ""]))
pred = set(zip(m.a, m.b)); judged = {p for p in pred if p[0] in rows}
tp = len(judged & truth); P = tp / max(1, len(judged)); R = tp / len(truth)
print(f"predictions total={len(pred):,} judgeable={len(judged):,} (unjudged={len(pred)-len(judged):,})")
print(f"true pairs={len(truth):,} TP={tp:,} FP={len(judged)-tp:,} FN={len(truth)-tp:,}")
print(f"precision={P:.4f} recall={R:.4f} F1={2*P*R/(P+R):.4f}")
