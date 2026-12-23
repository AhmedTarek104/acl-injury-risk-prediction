"""Rerun of Model 1, following ANALYSIS_PLAN.md.

    python src/rerun_model1.py --counts   injury counts and leak check, no models
    python src/rerun_model1.py            the planned comparisons
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import FEATURES_M1, WELLNESS_COLS
from data_loader import build_panel, impute_soccermon, load_soccermon_raw
from features import (add_acwr_features, add_days_since_injury, add_forward_injury_labels, add_rolling_features,
                      add_wellness_composite, fill_rolling_nans)

ROOT = Path(__file__).resolve().parent.parent
RAW, OUT = ROOT / "data" / "raw", ROOT / "outputs"

WINDOW, JOIN_GAP, RECOVERY, ACTIVE, HISTORY_CAP = 7, 14, 14, 14, 90
TEST_START, SEED, GROUPS, RESAMPLES, FLAG_SHARE = pd.Timestamp("2021-01-01"), 42, 5, 2000, 0.10
LOADS = ["acwr", "atl", "ctl28", "strain", "monotony"]
FLAGS = [f"{c}_observed" for c in WELLNESS_COLS]
LOAD_WELLNESS = [f for f in FEATURES_M1 if f not in FLAGS and f != "days_since_injury"]
INPUTS = {
    "Injury history": ["days_since_report"],
    "Load and wellness": LOAD_WELLNESS,
    "Everything": LOAD_WELLNESS + ["days_since_report"] + FLAGS,
    "Missing report flags": FLAGS,
}


# ── Injuries ──────────────────────────────────────────────────────────────────

def read_reports(raw):
    """One row per player and day, with the set of body parts named."""
    r = raw.rename(columns={"player_name": "player_id", "timestamp": "date"}).copy()
    r["player_id"] = r.player_id.str.lower()
    r["date"] = pd.to_datetime(r.date, format="%d.%m.%Y")
    r["parts"] = r.type.map(lambda t: frozenset(json.loads(t)) if isinstance(t, str) else frozenset())
    r = r[r.parts.map(len) > 0]
    return r.groupby(["player_id", "date"]).parts.agg(lambda s: frozenset().union(*s)).reset_index()


def join_reports(reports, gap=JOIN_GAP, same_part=False):
    """Separate injuries: first and last report date of each."""
    out = []
    for player, g in reports.sort_values("date").groupby("player_id"):
        mine = []
        for day, parts in zip(g.date, g.parts):
            match = next((e for e in reversed(mine) if (day - e["last"]).days <= gap
                          and (not same_part or parts & e["parts"])), None)
            if match:
                match.update(last=day, parts=match["parts"] | parts, reports=match["reports"] + 1)
            else:
                mine.append({"player_id": player, "start": day, "last": day, "parts": parts, "reports": 1})
        out += mine
    return pd.DataFrame(out)


# ── Days used, label and inputs ───────────────────────────────────────────────

def add_status(panel, injuries, reports):
    """Label, injured days, active days and days since the last report. Only `label` looks forward."""
    parts = []
    for player, g in panel.sort_values("date").groupby("player_id"):
        g = g.copy()
        day = g.date.to_numpy()
        mine = injuries[injuries.player_id == player]
        starts, lasts = mine.start.to_numpy(), mine["last"].to_numpy()
        ahead = (starts[None, :] - day[:, None]) / np.timedelta64(1, "D")
        g["label"] = ((ahead >= 1) & (ahead <= WINDOW)).any(1).astype(int)
        after_last = (day[:, None] - lasts[None, :]) / np.timedelta64(1, "D")
        g["injured"] = ((ahead <= 0) & (after_last <= RECOVERY)).any(1)
        seen = reports[reports.player_id == player].date.to_numpy()
        since = (day[:, None] - seen[None, :]) / np.timedelta64(1, "D")
        since = np.where(since >= 0, since, HISTORY_CAP)
        g["days_since_report"] = np.minimum(since.min(1), HISTORY_CAP) if len(seen) else HISTORY_CAP
        used_app = (g[FLAGS].max(axis=1) > 0) | (g.daily_load > 0)
        g["active"] = used_app.astype(int).rolling(ACTIVE, min_periods=1).max().astype(bool)
        g["full_window"] = g.date <= panel.date.max() - pd.Timedelta(days=WINDOW)
        parts.append(g)
    df = pd.concat(parts)
    return df.assign(used=df.active & ~df.injured & df.full_window)


def add_inputs(df):
    """The thesis load and wellness inputs. Fill values come from the training year only."""
    df = df.sort_values(["player_id", "date"]).copy()
    typical = df.loc[df.date < TEST_START, WELLNESS_COLS].median()
    df[WELLNESS_COLS] = df.groupby("player_id")[WELLNESS_COLS].ffill(limit=7).fillna(typical)
    df[LOADS] = df[LOADS].fillna(0)
    return fill_rolling_nans(add_wellness_composite(add_acwr_features(add_rolling_features(df))))


def split(df):
    used = df[df.used]
    train = used[used.date < TEST_START - pd.Timedelta(days=WINDOW)]
    return train, used[used.date >= TEST_START]


# ── Models and scores ─────────────────────────────────────────────────────────

def make_model(kind):
    if kind == "Random forest":
        return RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=10, class_weight="balanced",
                                      random_state=SEED, n_jobs=8)
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))


def fit_score(kind, cols, train, test):
    return make_model(kind).fit(train[cols], train.label).predict_proba(test[cols])[:, 1]


def unseen_score(kind, cols, train, test):
    """Score each player with a model trained only on other players."""
    players = np.random.default_rng(SEED).permutation(np.sort(test.player_id.unique()))
    out = pd.Series(np.nan, index=test.index)
    for group in np.array_split(players, GROUPS):
        rows = test.player_id.isin(group)
        out[rows] = fit_score(kind, cols, train[~train.player_id.isin(group)], test[rows])
    return out.to_numpy()


def metrics(score, y, weight):
    """ROC AUC, and precision and recall for the top 10% of days, with ties shared."""
    _, rank = np.unique(-np.asarray(score), return_inverse=True)      # 0 is the highest risk
    pos, neg = np.bincount(rank, weight * y), np.bincount(rank, weight * (1 - y))
    if pos.sum() == 0 or neg.sum() == 0:
        return np.nan, np.nan, np.nan
    auc = (pos * (neg.sum() - neg.cumsum() + neg / 2)).sum() / (pos.sum() * neg.sum())
    days = pos + neg
    budget = FLAG_SHARE * days.sum()
    share = np.clip((budget - (days.cumsum() - days)) / np.where(days > 0, days, 1), 0, 1)
    caught = (share * pos).sum()
    return auc, caught / budget, caught / pos.sum()


def injuries_caught(score, test, injuries):
    """Share of separate injuries with a flagged day in the week before. Ties count as a chance."""
    score = np.asarray(score)
    levels, inv, size = np.unique(-score, return_inverse=True, return_counts=True)
    share = np.clip((FLAG_SHARE * len(score) - (size.cumsum() - size)) / size, 0, 1)[inv]
    chance = []
    for e in injuries.itertuples():
        ahead = (e.start - test.date).dt.days
        rows = ((test.player_id == e.player_id) & ahead.between(1, WINDOW)).to_numpy()
        if rows.any():
            chance.append(1 - np.prod(1 - share[rows]))
    return float(np.mean(chance)), len(chance)


def evaluate(scores, test):
    """Every score with 95% intervals from the same resamples of players."""
    y = test.label.to_numpy()
    code, players = pd.factorize(test.player_id)
    rng = np.random.default_rng(SEED)
    draws = [np.bincount(rng.integers(0, len(players), len(players)), minlength=len(players))[code] for _ in range(RESAMPLES)]
    one = np.ones(len(y))
    point = {k: metrics(s, y, one) for k, s in scores.items()}
    boot = {k: np.array([metrics(s, y, w) for w in draws]) for k, s in scores.items()}
    return point, boot


def interval(values):
    return [round(float(v), 3) for v in np.nanpercentile(values, [2.5, 97.5])]


# ── Report ────────────────────────────────────────────────────────────────────

def load():
    raw = load_soccermon_raw(str(RAW))
    reports = read_reports(raw["injury"])
    panel = build_panel(raw)
    for c in WELLNESS_COLS:
        panel[f"{c}_observed"] = panel[c].notna().astype(int)
    injuries = join_reports(reports)
    return raw, reports, injuries, add_status(panel, injuries, reports)


def count(raw, reports, injuries, df):
    train, test = split(df)
    thesis_test = np.sort(df.date.to_numpy())[int(len(df) * 0.8)]

    def usable(part):
        hit = 0
        for e in injuries.itertuples():
            ahead = (e.start - part.date).dt.days
            hit += ((part.player_id == e.player_id) & ahead.between(1, WINDOW)).any()
        return int(hit)

    def size(part):
        return {"days": len(part), "players": int(part.player_id.nunique()), "marked_days": int(part.label.sum()),
                "marked_pct": round(100 * float(part.label.mean()), 2), "separate_injuries": usable(part),
                "injured_players": int(part[part.label == 1].player_id.nunique())}

    rules = {f"within {g} days": join_reports(reports, g) for g in (7, 14, 28)}
    rules["within 14 days, same body part"] = join_reports(reports, 14, True)
    # Leak check 1: do reports stop when a player is hurt?
    df = df.sort_values(["player_id", "date"])
    seen = df.set_index(["player_id", "date"])[FLAGS].max(axis=1)
    active = df[df.active].set_index(["player_id", "date"]).index
    near, weeks, weeks_active = set(), {}, {}
    for lo, hi in ((-28, -15), (-14, -8), (-7, -1), (0, 0), (1, 7), (8, 14), (15, 28)):
        keys = [(e.player_id, e.start + pd.Timedelta(days=k)) for e in injuries.itertuples() for k in range(lo, hi + 1)]
        keys = [k for k in keys if k in seen.index]
        near.update(keys)
        weeks[f"{lo} to {hi}"] = round(100 * float(seen.loc[keys].mean()), 1)
        weeks_active[f"{lo} to {hi}"] = round(100 * float(seen.loc[[k for k in keys if k in active]].mean()), 1)
    other = active.difference(pd.MultiIndex.from_tuples(sorted(near), names=active.names))
    return {
        "report_rows": len(raw["injury"]), "report_days": len(reports), "players_with_reports": int(reports.player_id.nunique()),
        "separate_injuries_by_rule": {k: {"all": len(v), "2020": int((v.start < TEST_START).sum()), "2021": int((v.start >= TEST_START).sum())}
                                      for k, v in rules.items()},
        "injuries_reported_more_than_once": int((injuries.reports > 1).sum()),
        "thesis_test_period": {"from": str(pd.Timestamp(thesis_test).date()), "separate_injuries": int((injuries.start >= thesis_test).sum())},
        "days": {"all": len(df), "active": int(df.active.sum()), "active_and_injured": int((df.active & df.injured).sum())},
        "training": size(train), "test": size(test),
        "wellness_report_pct_by_day_from_injury": weeks,
        "wellness_report_pct_by_day_from_injury_active_days": weeks_active,
        "wellness_report_pct_other_active_days": round(100 * float(seen.loc[other].mean()), 1),
    }


def explain_thesis(raw):
    """The thesis setup with its own label, then with only the label corrected."""
    df = fill_rolling_nans(add_days_since_injury(add_wellness_composite(add_acwr_features(
        add_rolling_features(impute_soccermon(build_panel(raw)))))))
    df["old"] = df.groupby("player_id").injury.transform(lambda x: x.shift(-1).rolling(7, min_periods=1).max())
    df = df.sort_values("date", kind="stable")
    cut = df.date.iloc[int(len(df) * 0.8)]
    fixed = add_forward_injury_labels(df.sort_values(["player_id", "date"])).assign(old=lambda d: d.injury_next_7d)
    out = {}
    for name, d in (("thesis label", df.dropna(subset=["old"])), ("label corrected, nothing else", fixed)):
        d = d.assign(label=d.old.astype(int))
        train, test = d[d.date < cut], d[d.date >= cut]
        s = fit_score("Random forest", FEATURES_M1, train, test)
        out[name] = {"roc_auc": round(float(metrics(s, test.label.to_numpy(), np.ones(len(test)))[0]), 3), "marked_days": int(test.label.sum())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", action="store_true")
    only_counts = ap.parse_args().counts
    OUT.mkdir(exist_ok=True)
    raw, reports, injuries, df = load()
    counts = count(raw, reports, injuries, df)
    (OUT / "rerun_counts.json").write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")
    if only_counts:
        print(json.dumps(counts, indent=1))
        return
    train, test = split(add_inputs(df))
    scores = {("Same players", "None", "Constant guess"): np.full(len(test), train.label.mean())}
    for kind in ("Random forest", "Logistic regression"):
        for name, cols in INPUTS.items():
            scores["Same players", kind, name] = fit_score(kind, cols, train, test)
            scores["Unseen players", kind, name] = unseen_score(kind, cols, train, test)
    point, boot = evaluate(scores, test)
    rows = []
    for key, s in scores.items():
        (auc, prec, rec), b = point[key], boot[key]
        found, total = injuries_caught(s, test, injuries)
        rows.append({"test": key[0], "model": key[1], "inputs": key[2],
                     "roc_auc": round(float(auc), 3), "roc_auc_95": interval(b[:, 0]),
                     "precision": round(float(prec), 4), "precision_95": interval(b[:, 1]),
                     "recall": round(float(rec), 3), "recall_95": interval(b[:, 2]),
                     "injuries_caught": round(found, 3), "injuries": total})
    gaps = {}
    for where in ("Same players", "Unseen players"):
        for kind in ("Random forest", "Logistic regression"):
            a, b = (where, kind, "Load and wellness"), (where, kind, "Injury history")
            gaps[f"{where}, {kind}"] = {"load_and_wellness_minus_history": round(float(point[a][0] - point[b][0]), 3),
                                        "95": interval(boot[a][:, 0] - boot[b][:, 0])}
    result = {"results": rows, "main_comparison": gaps, "explaining_the_thesis_score": explain_thesis(raw)}
    (OUT / "rerun_results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False))
    print(json.dumps({k: result[k] for k in ("main_comparison", "explaining_the_thesis_score")}, indent=1))


if __name__ == "__main__":
    main()
