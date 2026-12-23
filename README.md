# Injury risk in football: BSc thesis

Ahmed Tarek, The American University in Cairo, 2026. Supervised by Dr. Noha Youssef.

> **Correction, December 2026.** The label for Model 1 was built the wrong way round, so its ROC AUC of 0.964 is **not** a forecast of future injuries. With only the label corrected, the same setup scores **0.51**, where 0.5 is a coin flip. The notebook and report are kept as submitted.

## Short answer

**Can training load and wellness reports warn us before an injury? This data can't tell.** It holds only 29 separate injuries, and only 8 fall in the test year. A careful rerun found no evidence of a warning, but 8 injuries are too few to rule one out.

## What it is

A research prototype with three models. It is not a clinical tool.

| Model | Data | Score in the thesis | What the score really shows |
|---|---|---|---|
| 1. Training load | SoccerMon: 50 players, 36,550 daily records | 0.964 | Mostly spots players who were just injured |
| 2. Movement | SportsPose: 261 clips, 24 people | 0.993 | Learned the rule that made the label |
| 3. Combined | 5,000 simulated athletes | 0.928 | Simulation only, built on models 1 and 2 |

**Where the data comes from:** [SoccerMon](https://zenodo.org/records/10033832) covers two elite women's football teams in Norway in 2020 and 2021. Nothing here has been tested on men, on other levels of play or in other countries.

## What went wrong in Model 1

Each day should be marked as high risk if an injury comes in the next 7 days. The notebook used `shift(-1).rolling(7).max()`, which looks backwards. For one injury it marks 7 days: the day before, the day itself and the 5 days after. **Six of the seven are on or after the injury.** One input was days since the last injury, so the model could read the answer almost directly.

I ran the thesis setup again on the real data, changing only the label:

| Label | ROC AUC |
|---|---|
| As submitted | 0.955 (0.964 in the thesis, which also used SMOTE) |
| Corrected | **0.509** |

This shows where the high score came from. The 0.509 itself is rough, because that test period holds only 5 separate injuries.

The cross validation scores (0.979 and 0.973) and the 14 day result (0.984) use the same kind of label, so they are inflated too.

## The rerun

The label, split, metric and comparisons were written in [ANALYSIS_PLAN.md](ANALYSIS_PLAN.md) and committed before any model was run. The test data was scored once.

**1. How many injuries are there?** The 156 days with an injury report are 29 separate injuries in 15 players, once reports 14 days or less apart are joined. The thesis test period held 5. The new test year, 2021, holds 8, in 5 players. The plan set 30 as the least needed to trust a score, so **no score below should be trusted, high or low.**

**2. Which days count?** Only days when the player was using the app and was not already injured. Training is 2020 and the test is 2021, with the last 7 days of 2020 left out.

**3. Do missing reports give the answer away?** Not in the way we feared. Players don't stop reporting when they are hurt. On active days they send a wellness report 93% of the time on the day of an injury and 77% in the week after, against 74% on other days. The flags alone score 0.42 in the rerun, so they don't leak the answer there.

**4. The results** (random forest, the main model in the plan):

| Inputs | Same players | Players never seen | Precision | Recall | Injuries caught |
|---|---|---|---|---|---|
| Constant guess | 0.50 | 0.50 | 0.4% | 10% | 4.2 of 8 |
| Injury history alone | 0.48 (0.45 to 0.51) | 0.49 (0.32 to 0.68) | 0.5% (0.1 to 1.0) | 12% (9 to 14) | 4.4 of 8 |
| **Load and wellness** | **0.61 (0.37 to 0.71)** | 0.60 (0.37 to 0.72) | 0.2% (0.0 to 0.4) | 5% (0 to 10) | 2 of 8 |
| Everything together | 0.56 (0.29 to 0.68) | 0.58 (0.36 to 0.70) | 0.1% (0.0 to 0.2) | 2% (0 to 6) | 1 of 8 |

The two middle columns are ROC AUC. Brackets are 95% intervals from resampling players. Precision, recall and injuries caught are for the same players, when the riskiest 10% of days are flagged. Tied days share the flags, so some counts are not whole numbers.

**What it means**

- The interval for load and wellness includes 0.5, so there is no evidence of a warning.
- It beats injury history by 0.13, but the interval runs from 0.14 worse to 0.26 better.
- As an alarm it did worse than chance here: 2 injuries caught, against about 4 from flagging days at random.
- Logistic regression agrees: 0.56 for load and wellness (0.17 to 0.75). All results are in [`outputs/rerun_results.json`](outputs/rerun_results.json).

**What the intervals miss:** they don't include the uncertainty from training on one season with 14 usable injuries. The end of each injury is also assumed (14 days after the last report), because the data gives no recovery date.

## Why another study got 0.618

[SoccerGuard](https://arxiv.org/abs/2411.08901) (Bartels and others, 2024) also used SoccerMon. Its best ROC AUC was 0.618, from a random forest that caught 1.4% of injuries at its normal threshold.

The gap to 0.964 comes from the label error: correcting it removes the whole advantage. The rerun's 0.61 is close to their 0.618, but that is **not** a confirmation, because the interval is far too wide. The two studies also differ:

| | SoccerGuard | This rerun |
|---|---|---|
| Label | Injury in the next 7 sessions | New injury in the next 7 days |
| Inputs listed | Training load, wellness, GPS | Training load, wellness |
| Injuries | 43 in 18 players, completed from medical staff reports | 29 in 15 players, from player reports only |
| Testing | Average of 45 random splits | One season to train, the next to test |

## Limits of Models 2 and 3

- Model 2's label is a rule: knee flexion below 45 degrees, and knee valgus above the 60th percentile for that activity. Both measurements are also inputs, so 0.993 shows that the model learned the rule again. It does not show that it predicts ACL injury.
- Model 3 uses simulated athletes, because I found no public dataset with both kinds of data for the same players.

## Next steps

1. Get more injuries. About 100 in the test are needed before a score means much, so this needs several clubs or many seasons.
2. Get injury and return dates from medical staff instead of joining player reports.
3. Retrain Model 2 without the two measurements that define its label.

## Files

```
ANALYSIS_PLAN.md       the rules for the rerun, written first
notebooks/, reports/   the thesis, as submitted
src/                   the thesis steps as modules, with the corrected label
src/rerun_model1.py    the rerun
outputs/               counts and results of the rerun
tests/                 checks on the label, split, inputs and scores
data/README.md         how to get the data
```

```bash
pip install -r requirements.txt
python src/rerun_model1.py --counts   # injuries and report habits
python src/rerun_model1.py            # all comparisons, about a minute
python -m unittest discover -s tests
```
