# Problem A - The Reconciler

Run: `./run.sh register_a.csv register_b.csv matches.csv` (Linux x86_64, Python 3.11/3.12, offline, one core).
Setup details: SETUP.md. Missing packages are installed offline from `wheelhouse/` (3.11) or `wheelhouse312/` (3.12) into `./.venv` on first run (~30 s).

## Method
1. `norm.py`: canonical names (abbreviations, legal forms incl. dotted/translated, "&"/and, O/S), dates parsed with dd/mm vs mm/dd ambiguity kept as alternatives.
2. `cands.py`: candidates from exact canonical name, char 3-5-gram and word TF-IDF top-N, shared first word within jurisdiction/city (fuzzy filtered), same city/jurisdiction + same full date.
3. `feats.py`: 26 features (name similarities, first/last word, legal form, jurisdiction, city, address, year/full-date agreement and conflict, missingness flags).
4. `model.pkl`: gradient-boosted classifier trained by `train.py` on sample_key.csv. Pairs are kept if p>=0.30 and within 0.10 of the best for their A row and 0.30 of the best for their B row (one-to-many allowed).

## Data facts that matter
- Columns are record_id, name, jurisdiction, city, address_line, incorporated, registry_ref. There are no phone/email fields; registry_ref differs between the files, so it is not used.
- sample_key.csv has 2,569 rows over 2,500 A rows; 920 rows have an empty B id (no match exist). True pairs: 1,649.
- The key covers only 2,500 of 50,000 A rows. Correct scoring uses only predictions for those A rows. Scoring all predictions against the key (or dividing recall by 2,569 rows) gives precision ~5% and recall ~61%, which is a measurement artifact.

## Evidence and limits
See claims.json. Cross-validated (5-fold by A row) numbers are the honest estimate; the in-sample number is optimistic.
Blocking rules were designed after inspecting misses on the sample key. About 5% of true pairs (renamed companies with no usable clue) are unreachable.
`reconcile_v8_backup.py` is the earlier V8 script, kept for reference.

If the executable bit is lost when unzipping (some tools drop it), use: `bash run.sh register_a.csv register_b.csv matches.csv`.

## Scoring the sample key correctly
`python evaluate.py matches.csv sample_key.csv` scores only the A rows the key covers (current output: P 0.997, R 0.947, F1 0.971 in-sample; nested CV 0.987 / 0.939 / 0.962).
Scoring every prediction against the key, or dividing recall by the 2,569 key rows, produces P~0.05, R~0.61 - a measurement artifact, not matching quality. Experiments: EXPERIMENTS.md.
