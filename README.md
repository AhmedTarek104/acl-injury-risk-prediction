# Injury risk in football: BSc thesis

Ahmed Tarek, The American University in Cairo, 2026. Supervised by Dr. Noha Youssef.

> **Correction, December 2026.** The label for Model 1 was built the wrong way round, so its ROC AUC of 0.964 is **not** a forecast of future injuries. The notebook and report are kept as submitted. The label code in `src/features.py` is now corrected and tested, but the model has not been rerun.

## What it is

A research prototype with three models. It is not a clinical tool.

| Model | Data | Reported ROC AUC | What the score really shows |
|---|---|---|---|
| 1. Training load | SoccerMon: 50 players, 36,550 daily records | 0.964 | Mostly spots players who were just injured |
| 2. Movement | SportsPose: 261 clips, 24 people | 0.993 | Learned the rule that made the label |
| 3. Combined | 5,000 simulated athletes | 0.928 | Simulation only, built on models 1 and 2 |

**Where the data comes from:** [SoccerMon](https://zenodo.org/records/10033832) covers two elite women's football teams in Norway in 2020 and 2021. Nothing here has been tested on men, on other levels of play or in other countries.

## What went wrong in Model 1

Each day should be marked as high risk if an injury comes in the next 7 days. The notebook used `shift(-1).rolling(7).max()`, which looks backwards. For one injury it marks 7 days: the day before, the day itself and the 5 days after. **Six of the seven are on or after the injury.**

One of the inputs is `days_since_injury`, so the model could read the answer almost directly. That is why this input carries nearly all the score (importance 0.460, next highest 0.006).

`tests/test_labels.py` shows the size of the problem. It places injuries at random, so nothing can predict them, then scores `days_since_injury` alone:

| Label | ROC AUC (0.5 is a coin flip) |
|---|---|
| As submitted | about 0.93 |
| Corrected | about 0.5 |

The cross validation scores (0.979 and 0.973) and the 14 day result (0.984) use the same kind of label, so they are inflated too.

## Why another study got 0.618

[SoccerGuard](https://arxiv.org/abs/2411.08901) (Bartels and others, 2024) also used SoccerMon. Its best ROC AUC was 0.618, from a random forest that caught 1.4% of injuries at its normal threshold.

| | SoccerGuard | This thesis |
|---|---|---|
| Label | Injury in the next 7 sessions | Meant to be the next 7 days, but mostly past days |
| Inputs listed | Training load, wellness, GPS | Training load, wellness, days since last injury |
| Injuries | 43 in 18 players, completed from medical staff reports | 156 daily injury reports |
| Players | 37 | 50 |
| Testing | Average of 45 random splits | One split by date, 35 high risk days in the test |

The label error is the main reason for the gap. The other differences mean the two numbers would not match exactly even after a fix. The study does not say whether injury history was an input. A corrected Model 1 should be expected to land much closer to 0.6 than to 0.96.

## Limits of Models 2 and 3

- Model 2's label is a rule: knee flexion below 45 degrees, and knee valgus above the 60th percentile for that activity. Both measurements are also inputs, so 0.993 shows that the model learned the rule again. It does not show that it predicts ACL injury.
- Model 3 uses simulated athletes, because I found no public dataset with both kinds of data for the same players.

## Next steps

1. Rerun Model 1 with the corrected label, with and without `days_since_injury`.
2. Count reports of the same injury once, and predict first injuries separately from repeat ones.
3. Retrain Model 2 without the two measurements that define its label.

## Files

```
notebooks/   the full notebook, as submitted
reports/     the thesis report, as submitted
src/         the same steps as modules, with the corrected label
tests/       label checks
```

```bash
python -m unittest discover -s tests
```
