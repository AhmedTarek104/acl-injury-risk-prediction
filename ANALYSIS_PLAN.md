# Analysis plan: rerun of Model 1

Ahmed Tarek, 23 December 2026. Written and committed before any new model was run.

**Question:** on a day when a player is not injured, do her training load and wellness reports say whether she will report a new injury in the next 7 days?

## What was already known when this was written

- The thesis label looked backwards, so the thesis score of 0.964 is not a forecast.
- The thesis test period (the last 20% of days) held only 35 marked days, which means very few separate injuries.
- Another study on this dataset, SoccerGuard, reported a best ROC AUC of 0.618.
- Only the column names and date formats of the raw files had been looked at. No injuries had been counted and no model had been run on the corrected label.

## Data

`subjective.zip` from [Zenodo record 10033832](https://zenodo.org/records/10033832) (md5 `a3e86aeca611f77c9331a535eae00bf7`): 50 players from two elite women's teams in Norway, 2020 and 2021. The raw files stay out of git.

## Definitions

- **Separate injury:** reports by the same player belong to one injury when each comes 14 days or less after the one before, whatever body part is named. The injury starts on its first report. Reports that name no body part are not counted. Counts are also shown for 7 and 28 days, and for joining only when a body part matches. Those are for information, and no model uses them.
- **Injured days:** from the first report until 14 days after the last report of that injury. The files give no recovery date, so this is an assumption.
- **Active days:** the player sent at least one wellness report or had some training load in the last 14 days, counting today. This keeps out long stretches when a player was not using the app.
- **Days used:** active days on which the player is not injured.
- **Label:** 1 if a new injury starts in the next 7 days, not counting today. Otherwise 0. Days whose next 7 days run past the end of the data are dropped.
- **Timing of inputs:** everything known by the end of the day. Nothing later.

## Split

- **Training:** 2020. The last 7 days of 2020 are left out, so no training label looks into 2021.
- **Test:** 2021.

One full year each, because the league season runs inside a calendar year. The thesis split is not used because its test period was already known to be too small.

**Players never seen:** players are placed at random in 5 groups (seed 42). Each group's 2021 days are scored by a model trained on the 2020 days of the other four groups. The test days are the same as in the main test.

## Comparisons, all on the same test days

| Name | Inputs |
|---|---|
| Constant guess | None. Every day gets the same risk |
| Injury history | Days since the last injury report, capped at 90. Players with no earlier report get 90 |
| **Load and wellness** | The 30 thesis inputs on training load and wellness. No injury history, no missing report flags |
| Everything | Load and wellness, injury history and the 5 missing report flags |
| Missing report flags | The 5 flags alone. This is a check for leaks, not a candidate model |

Missing wellness values are carried forward for up to 7 days, then filled with the median of the training data.

## Models

Two types, with settings fixed now and never tuned:

- **Random forest:** the thesis settings (300 trees, depth 8, at least 10 days per leaf, balanced classes, seed 42).
- **Logistic regression:** standardised inputs, scikit learn defaults, balanced classes.

SMOTE is not used, because balanced class weights do the same job without inventing players.

## Metrics

- **Main result:** ROC AUC of the random forest with load and wellness, on the 2021 test days.
- **Main comparison:** that ROC AUC minus the one for injury history alone, same model type.
- **Precision and recall:** when the 10% of test days with the highest risk are flagged. Ties are shared equally. Also the share of separate injuries with at least one flagged day in the 7 days before.
- **Intervals:** 95%, from 2,000 resamples of whole players in the test data. They do not include the uncertainty from training on one season.

## How the result will be read

- Fewer than 30 separate injuries in the test: too few to trust any score, whether high or low. Common guidance asks for at least 100.
- The main interval includes 0.5: no evidence that load and wellness give a warning.
- The interval for the main comparison includes 0: no evidence that they add to injury history.
- A result near 0.5 is reported as it is.

## Checks for leaks

1. Share of days with a wellness report in the 28 days before and after an injury starts, compared with other active days.
2. The missing report flags alone, scored like the other comparisons.

## A check on the explanation, not a result

To confirm that the label error caused the 0.964, the thesis setup (its split, its 36 inputs, its random forest, no SMOTE) is run twice: once with the thesis label and once with only the label corrected.

## Rules

One run on the test data. No new inputs, settings, splits or definitions after seeing a score. Anything that has to change is written below with the reason.

## Changes after this plan

1. Leak check 1 compared all days around an injury with other active days, which is not like for like. The same shares are now also shown for active days only. Changed after the counts were seen and before any model was run.
