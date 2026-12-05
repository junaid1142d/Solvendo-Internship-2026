# Experiments

All experiments are scored using the `evaluate.py` logic. Evaluation is restricted to A-side records covered by `sample_key.csv`, which contains 1,649 true matching pairs.

The out-of-fold predictions use five-fold cross-validation grouped by A-side record. The candidate set contains 601,267 pairs, with candidate recall of 0.9485.

| Experiment | Precision | Recall | F1 | Pairs judged | TP |
|---|---:|---:|---:|---:|---:|
| ABL A: name features only | 0.9392 | 0.9266 | 0.9328 | 1627 | 1528 |
| ABL B: name+jurisdiction | 0.9771 | 0.9327 | 0.9544 | 1574 | 1538 |
| ABL C: name+jur+city/addr | 0.9885 | 0.9357 | 0.9614 | 1561 | 1543 |
| ABL D: name+jur+date | 0.9816 | 0.9357 | 0.9581 | 1572 | 1543 |
| ABL E: all features | 0.9917 | 0.9375 | 0.9638 | 1559 | 1546 |
| ABL F: all minus missingness flags | 0.9917 | 0.9375 | 0.9638 | 1559 | 1546 |
| RULE th.5 no margins (many-to-many allowed) | 0.9884 | 0.9357 | 0.9601 | 1557 | 1539 |
| RULE th.3 A-margin .1 only | 0.9917 | 0.9375 | 0.9638 | 1559 | 1546 |
| RULE th.3 A+B margins .1/.3 (shipped) | 0.9917 | 0.9375 | 0.9638 | 1559 | 1546 |
| RULE th.3 strict one-to-one (mga=mbg=0) | 0.9920 | 0.9078 | 0.9481 | 1509 | 1497 |
| RULE th.9 A+B margins | 0.9961 | 0.9175 | 0.9552 | 1519 | 1513 |
| RULE th.1 A+B margins | 0.9848 | 0.9424 | 0.9631 | 1578 | 1554 |
| RULE th.5 A+B margins | 0.9942 | 0.9327 | 0.9625 | 1547 | 1538 |
| MODEL logistic regression | 0.9866 | 0.9363 | 0.9608 | 1565 | 1544 |
| MODEL boosting (shipped) | 0.9917 | 0.9375 | 0.9638 | 1559 | 1546 |
| HANDWEIGHT v8-style th0.96 floor0.94 m0.01 | 0.9931 | 0.8757 | 0.9307 | 1454 | 1444 |
| HANDWEIGHT v8-style th0.9 floor0.88 m0.05 | 0.9515 | 0.9169 | 0.9339 | 1589 | 1512 |
| HANDWEIGHT v8-style th0.84 floor0.76 m0.025 | 0.8542 | 0.9192 | 0.8858 | 1776 | 1517 |

## Other experiments

- Extra renamed-company blocking using the same jurisdiction, city and year with candidate caps of 6 and 30 achieved candidate recall of 0.9491 and 0.9515, with F1 of 0.9620 and 0.9626 respectively, compared with the baseline F1 of 0.9638. It was rejected.
- Smaller retrieval using character top 6 and word top 4 achieved candidate recall of 0.9218 versus 0.9424 earlier at the same stage. It was rejected.
- A two-stage model with consistency features achieved F1 of 0.9658 versus 0.9638, an improvement of 0.002. It was rejected because of additional complexity.
- Out-of-fold calibration: the highest probability bin at p >= 0.95 had observed positive rate 0.997. Middle bins from 0.05 to 0.95 contained approximately 120 of 30,000 pairs and were roughly calibrated. Observed rates were approximately 0.23, 0.41, 0.55, 0.65 and 0.83, compared with mean predicted probabilities of 0.12, 0.30, 0.50, 0.70 and 0.90.