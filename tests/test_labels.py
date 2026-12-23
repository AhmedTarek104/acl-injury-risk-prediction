"""Checks the injury label, and shows what the label in the submitted notebook did."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from features import add_days_since_injury, add_forward_injury_labels  # noqa: E402


def thesis_label(df):
    """The label exactly as written in the submitted notebook."""
    return df.groupby("player_id")["injury"].transform(lambda x: x.shift(-1).rolling(7, min_periods=1).max())


def auc(label, score):
    """Chance that a random positive day scores higher than a random negative day."""
    ranks, n = pd.Series(np.asarray(score)).rank(), int(label.sum())
    return (ranks[np.asarray(label) == 1].sum() - n * (n + 1) / 2) / (n * (len(label) - n))


def panel(players, days, injuries):
    return pd.DataFrame({"player_id": np.repeat(np.arange(players).astype(str), days),
                         "date": np.tile(pd.date_range("2020-01-01", periods=days), players), "injury": injuries})


class Labels(unittest.TestCase):
    def test_one_injury_on_day_20(self):
        df = panel(1, 60, np.arange(60) == 20).astype({"injury": int})
        new = add_forward_injury_labels(df)
        self.assertEqual(new.index[new.injury_next_7d == 1].tolist(), list(range(13, 20)))
        self.assertEqual(new.index[new.injury_next_14d == 1].tolist(), list(range(6, 20)))
        old = thesis_label(df)
        self.assertEqual(old.index[old == 1].tolist(), list(range(19, 26)))  # 1 day before, 6 on or after

    def test_random_injuries_cannot_be_predicted(self):
        rng = np.random.default_rng(0)
        df = add_days_since_injury(panel(50, 731, (rng.random(50 * 731) < 0.0043).astype(int)))
        new = add_forward_injury_labels(df)
        old = thesis_label(df).dropna()
        fair, inflated = auc(new.injury_next_7d, -new.days_since_injury), auc(old, -df.loc[old.index, "days_since_injury"])
        print(f"\nrandom injuries, days since injury alone: corrected label {fair:.2f}, thesis label {inflated:.2f}")
        self.assertAlmostEqual(fair, 0.5, delta=0.05)
        self.assertGreater(inflated, 0.85)


if __name__ == "__main__":
    unittest.main()
