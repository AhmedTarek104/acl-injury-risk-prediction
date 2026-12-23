"""Checks the rerun on made up players whose right answers are known."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import rerun_model1 as r  # noqa: E402

D = pd.Timestamp


def reports(rows):
    return r.read_reports(pd.DataFrame(rows, columns=["player_name", "timestamp", "type"]))


def panel(players=("a",), start="2020-01-01", days=80):
    p = pd.DataFrame([(q, d) for q in players for d in pd.date_range(start, periods=days)], columns=["player_id", "date"])
    p["daily_load"] = 100.0
    for i, c in enumerate(r.WELLNESS_COLS + r.LOADS):
        p[c] = 3.0 + (np.arange(len(p)) + i) % 3
    for c in r.WELLNESS_COLS:
        p[f"{c}_observed"] = 1
    return p


class Injuries(unittest.TestCase):
    def test_repeat_reports_are_joined(self):
        rep = reports([("A", "01.02.2020", '{"left_knee":"minor"}'), ("A", "10.02.2020", '{"left_knee":"major"}'),
                       ("A", "24.02.2020", '{"head":"minor"}'), ("A", "10.03.2020", '{"head":"minor"}'),
                       ("B", "10.03.2020", '{"head":"minor"}'), ("B", "11.03.2020", "{}")])
        self.assertEqual(len(rep), 5)
        inj = r.join_reports(rep)
        self.assertEqual([(e.player_id, e.reports) for e in inj.itertuples()], [("a", 3), ("a", 1), ("b", 1)])
        self.assertEqual(len(r.join_reports(rep, 14, same_part=True)), 4)


class Status(unittest.TestCase):
    def setUp(self):
        self.rep = reports([("a", "10.02.2020", '{"left_knee":"minor"}'), ("a", "15.02.2020", '{"left_knee":"minor"}')])
        self.df = r.add_status(panel(), r.join_reports(self.rep), self.rep).set_index("date")

    def test_label_is_the_seven_days_before(self):
        self.assertEqual(self.df.index[self.df.label == 1].tolist(), list(pd.date_range("2020-02-03", "2020-02-09")))

    def test_injured_days_are_left_out(self):
        self.assertEqual(self.df.index[self.df.injured].tolist(), list(pd.date_range("2020-02-10", "2020-02-29")))
        self.assertFalse(self.df.used[self.df.injured].any())

    def test_history_only_looks_back(self):
        d = self.df.days_since_report
        self.assertEqual([d[D("2020-02-09")], d[D("2020-02-10")], d[D("2020-02-14")], d[D("2020-02-20")]], [90, 0, 4, 5])

    def test_future_changes_do_not_change_inputs(self):
        cut, p = D("2020-02-20"), panel()
        q = p.copy()
        q.loc[q.date > cut, ["daily_load"] + r.WELLNESS_COLS + r.LOADS] = 9.0
        cols = r.INPUTS["Everything"]
        a, b = (r.add_inputs(r.add_status(x, r.join_reports(self.rep), self.rep)).set_index("date").loc[:cut, cols] for x in (p, q))
        self.assertTrue(np.allclose(a.astype(float), b.astype(float)))

    def test_inactive_days_are_left_out(self):
        p = panel()
        off = p.date >= D("2020-01-20")
        p.loc[off, "daily_load"] = 0
        p.loc[off, r.FLAGS] = 0
        df = r.add_status(p, r.join_reports(self.rep), self.rep).set_index("date")
        self.assertTrue(df.active[D("2020-02-01")])
        self.assertFalse(df.active[D("2020-02-02")])

    def test_no_training_window_reaches_2021(self):
        df = r.add_status(panel(start="2020-11-01", days=120), r.join_reports(self.rep), self.rep)
        train, test = r.split(df)
        self.assertLess(train.date.max() + pd.Timedelta(days=r.WINDOW), D("2021-01-01"))
        self.assertEqual(test.date.min(), D("2021-01-01"))


class Scores(unittest.TestCase):
    def test_auc_matches_scikit_learn_with_ties_and_weights(self):
        rng = np.random.default_rng(0)
        s, y, w = rng.integers(0, 9, 400), rng.integers(0, 2, 400), rng.integers(0, 4, 400).astype(float)
        self.assertAlmostEqual(r.metrics(s, y, w)[0], roc_auc_score(y, s, sample_weight=w), places=9)

    def test_constant_guess(self):
        y = np.r_[np.ones(20), np.zeros(80)]
        self.assertTrue(np.allclose(r.metrics(np.ones(100), y, np.ones(100)), (0.5, 0.2, 0.1)))

    def test_top_ten_percent(self):
        y = np.zeros(100); y[[0, 1, 50, 51]] = 1
        self.assertTrue(np.allclose(r.metrics(-np.arange(100), y, np.ones(100))[1:], (0.2, 0.5)))

    def test_unseen_players_are_never_trained_on(self):
        seen, real = [], r.fit_score
        r.fit_score = lambda k, c, tr, te: seen.append(set(tr.player_id) & set(te.player_id)) or np.zeros(len(te))
        try:
            df = pd.DataFrame({"player_id": list("abcdefghij") * 3})
            out = r.unseen_score("x", [], df, df)
        finally:
            r.fit_score = real
        self.assertEqual((len(seen), set().union(*seen)), (5, set()))
        self.assertFalse(np.isnan(out).any())


if __name__ == "__main__":
    unittest.main()
