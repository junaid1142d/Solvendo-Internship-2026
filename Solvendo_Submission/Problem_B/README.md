# Problem B — The Verifier

Files:
- `claims.json`: original 30 claims supplied by Solvendo (reference copy)
- `answers.json`: final 30 verdicts and confidence values
- `claims_check.json`: expected score and calculation explanation
- `check_format.py`: Solvendo-provided format checker

Run the format checker from this folder:

```bash
python3 check_format.py answers.json claims.json
```

The checker validates structure only; it does not verify factual correctness.
