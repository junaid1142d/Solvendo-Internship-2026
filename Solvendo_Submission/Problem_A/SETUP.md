# Problem A - The Reconciler

## Run
    ./run.sh register_a.csv register_b.csv matches.csv

Needs Linux x86_64, Python 3.11 or 3.12, no internet. If numpy/scipy/pandas/scikit-learn/rapidfuzz/sparse-dot-topn
are missing, `run.sh` creates `./.venv` and installs them from `wheelhouse/` (3.11) or `wheelhouse312/` (3.12)
with `pip --no-index`. That one-time install takes ~30 s; run `./run.sh` once on any input beforehand if timing matters.
Runtime after install: ~48 s on one core (`taskset -c 0 ./run.sh ...`). Other Python versions: not supported.

## Files
- `reconcile.py` runtime; `norm.py` normalisation; `cands.py` candidate generation; `feats.py` 26 pair features
- `model.pkl` gradient-boosted classifier (scikit-learn 1.6.1), trained by `train.py` on `sample_key.csv`
- `train.py register_a.csv register_b.csv sample_key.csv --cv` retrains and prints cross-validated scores
- `check_format.py` format checker (run by run.sh); `claims.json` expected score

## Method (short)
Canonicalise names (abbreviations, legal forms, dotted forms) -> candidates (exact core, char and word TF-IDF top-N,
first-word+jurisdiction/city families, same full date) -> features (name similarities, city/jurisdiction/date
agreement incl. dd/mm vs mm/dd ambiguity) -> classifier -> keep pairs p>=0.30 within 0.10 of the best for their A row
and 0.30 of the best for their B row (one-to-many allowed).

## Evaluation caveat
The key only covers 2,500 A rows; score only predictions on those rows. Numbers are cross-validated, not holdout.
