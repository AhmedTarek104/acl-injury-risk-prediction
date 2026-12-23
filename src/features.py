"""
Feature engineering for both branches of the ACL Injury Risk Prediction framework.

Model 1 (SoccerMon): rolling workload averages, ACWR zones, wellness composites,
    missingness indicators, days_since_injury, and forward injury labels.
Model 2 (SportsPose): 3-D joint angle computation, valgus displacement, trunk lean,
    hip symmetry, angular velocity, activity-aware critical frame detection,
    per-clip feature extraction, and biomechanical risk labelling.
"""

import os
from typing import Dict

import numpy as np
import pandas as pd

from config import JOINTS, FLEX_THRESHOLD


# ── Model 1 — Workload Feature Engineering ───────────────────────────────────


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add rolling averages, load variability, and day-over-day deltas.

    Computes within-player rolling windows so future data never leaks
    into past rows.

    Args:
        df: Panel DataFrame sorted by (player_id, date).

    Returns:
        DataFrame with additional rolling and delta columns.
    """
    df = df.sort_values(["player_id", "date"]).copy()

    def roll(col: str, window: int, label: str) -> None:
        df[label] = (
            df.groupby("player_id")[col]
              .transform(lambda x: x.rolling(window, min_periods=1).mean())
        )

    roll("daily_load",    3,  "load_3d_avg")
    roll("daily_load",    7,  "load_7d_avg")
    roll("fatigue",       3,  "fatigue_3d_avg")
    roll("stress",        3,  "stress_3d_avg")
    roll("sleep_quality", 3,  "sleep_3d_avg")
    roll("acwr",          7,  "acwr_7d_avg")
    roll("strain",        7,  "strain_7d_avg")
    roll("monotony",      7,  "monotony_7d_avg")
    roll("soreness",      3,  "soreness_3d_avg")
    roll("mood",          3,  "mood_3d_avg")

    df["load_7d_std"] = (
        df.groupby("player_id")["daily_load"]
          .transform(lambda x: x.rolling(7, min_periods=2).std())
    )

    df["load_change"]     = df.groupby("player_id")["daily_load"].diff()
    df["fatigue_change"]  = df.groupby("player_id")["fatigue"].diff()
    df["stress_change"]   = df.groupby("player_id")["stress"].diff()
    df["soreness_change"] = df.groupby("player_id")["soreness"].diff()

    return df


def add_acwr_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add ACWR clinical zones (Gabbett 2016), a high-ACWR flag,
    and the ATL/CTL28 cross-check ratio.

    Zones: <0.8 = undertraining (0), 0.8–1.3 = optimal (1),
           1.3–1.5 = caution (2), >1.5 = danger (3), rest days = -1.

    Args:
        df: Panel DataFrame containing acwr, atl, ctl28 columns.

    Returns:
        DataFrame with acwr_zone, acwr_high, atl_ctl28_ratio columns added.
    """
    df = df.copy()

    df["acwr_zone"] = pd.cut(
        df["acwr"],
        bins=[-np.inf, 0.8, 1.3, 1.5, np.inf],
        labels=[0, 1, 2, 3],
    ).astype(float)
    df["acwr_zone"] = df["acwr_zone"].fillna(-1)
    df.loc[(df["acwr"] == 0) & (df["daily_load"] == 0), "acwr_zone"] = -1

    df["acwr_high"] = (df["acwr"] > 1.5).astype(int)
    df["atl_ctl28_ratio"] = (df["atl"] / (df["ctl28"] + 1e-8)).clip(upper=3.0)

    return df


def add_wellness_composite(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a composite wellness index where higher values indicate poorer recovery.

    Formula: fatigue + stress + soreness - mood - sleep_quality.
    Fatigue, stress, and soreness are adverse (higher = worse);
    mood and sleep quality are protective (higher = better).

    Args:
        df: Panel DataFrame with individual wellness columns present.

    Returns:
        DataFrame with wellness_composite column added.
    """
    df = df.copy()
    df["wellness_composite"] = (
        df["fatigue"] + df["stress"] + df["soreness"]
        - df["mood"] - df["sleep_quality"]
    )
    return df


def add_days_since_injury(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute days_since_injury for each player-day (clipped to 60).

    Days are counted from the most recent injury event. Rows before any
    injury event receive the neutral value of 60 (no injury history).
    This was the strongest predictor in Model 1.

    Args:
        df: Panel DataFrame containing player_id, date, injury columns.

    Returns:
        DataFrame with days_since_injury column added.
    """
    def _per_player(group: pd.DataFrame) -> pd.DataFrame:
        group = group.sort_values("date").copy()
        injury_dates = group[group["injury"] == 1]["date"]
        if len(injury_dates) == 0:
            group["days_since_injury"] = 60
            return group
        first_injury = injury_dates.min()
        group["days_since_injury"] = (
            group["injury"]
            .groupby((group["injury"] != group["injury"].shift()).cumsum())
            .cumcount()
        )
        group.loc[group["date"] < first_injury, "days_since_injury"] = 60
        group["days_since_injury"] = group["days_since_injury"].clip(upper=60)
        return group

    return df.groupby("player_id", group_keys=False).apply(_per_player)


def _injury_within(injury: pd.Series, days: int) -> pd.Series:
    """1 if any of the next `days` rows holds an injury. NaN if the window runs past the data."""
    return injury[::-1].shift(1).rolling(days).max()[::-1]


def add_forward_injury_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add injury labels for the next 7 and 14 days, not counting the day itself.

    Corrected after the thesis. The submitted notebook used
    shift(-1).rolling(7).max(), which looks backwards: it marks the day before an
    injury, the injury day and the five days after it. The scores in the report
    come from that version. See README.md for the rerun with this one.

    Args:
        df: Panel DataFrame sorted by (player_id, date), one row per player and day.

    Returns:
        DataFrame with injury_next_7d and injury_next_14d. The last 14 days of each
        player are dropped because their future is unknown.
    """
    df = df.copy()
    for days in (7, 14):
        df[f"injury_next_{days}d"] = df.groupby("player_id")["injury"].transform(_injury_within, days)
    df = df.dropna(subset=["injury_next_7d", "injury_next_14d"])
    return df.astype({"injury_next_7d": int, "injury_next_14d": int})


def fill_rolling_nans(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill NaNs introduced by rolling/diff operations with 0.

    These arise at the start of each player's time series where
    there are fewer rows than the rolling window requires.

    Args:
        df: Panel DataFrame after rolling features have been computed.

    Returns:
        DataFrame with affected columns filled.
    """
    fill_cols = [
        "load_7d_std", "load_change", "fatigue_change",
        "stress_change", "soreness_change",
    ]
    df = df.copy()
    df[fill_cols] = df[fill_cols].fillna(0)
    return df


def build_model1_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run the full Model 1 feature engineering pipeline in sequence.

    Args:
        df: Imputed SoccerMon panel from data_loader.impute_soccermon().

    Returns:
        Feature-complete panel ready for train/test split.
    """
    df = add_rolling_features(df)
    df = add_acwr_features(df)
    df = add_wellness_composite(df)
    df = add_days_since_injury(df)
    df = fill_rolling_nans(df)
    df = add_forward_injury_labels(df)
    return df


# ── Model 2 — Biomechanical Feature Engineering ──────────────────────────────


def angle_3d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """
    Compute the 3-D angle at joint b formed by vectors b->a and b->c.

    Returns 180° for fully extended, decreasing with flexion.

    Args:
        a, b, c: 3-D coordinate arrays (x, y, z).

    Returns:
        Angle in degrees [0, 180].
    """
    ba = a - b
    bc = c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def knee_flexion_conventional(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """
    Knee flexion in standard biomechanics convention (Hewett et al. 2005).

    Returns 0° when fully extended, increasing with flexion.

    Args:
        a: Hip joint coordinate.
        b: Knee joint coordinate.
        c: Ankle joint coordinate.

    Returns:
        Flexion angle in degrees.
    """
    return 180.0 - angle_3d(a, b, c)


def valgus_proxy(hip: np.ndarray, knee: np.ndarray, ankle: np.ndarray) -> float:
    """
    Estimate knee valgus as medial displacement from the hip-ankle line (frontal plane).

    Larger values indicate greater valgus deviation, a key ACL loading mechanism.

    Args:
        hip:   Hip joint coordinate.
        knee:  Knee joint coordinate.
        ankle: Ankle joint coordinate.

    Returns:
        Absolute lateral displacement of knee (metres or arbitrary units).
    """
    midpoint_x = (hip[0] + ankle[0]) / 2.0
    return abs(knee[0] - midpoint_x)


def trunk_lean(
    l_shoulder: np.ndarray,
    r_shoulder: np.ndarray,
    l_hip: np.ndarray,
    r_hip: np.ndarray,
) -> float:
    """
    Compute trunk lean as the angle of the mid-shoulder to mid-hip vector from vertical.

    Returns 0° when upright. Uses SportsPose coordinate convention where
    negative z points upward.

    Args:
        l_shoulder, r_shoulder: Left and right shoulder coordinates.
        l_hip, r_hip:           Left and right hip coordinates.

    Returns:
        Trunk lean angle in degrees.
    """
    mid_shoulder = (l_shoulder + r_shoulder) / 2.0
    mid_hip      = (l_hip + r_hip) / 2.0
    trunk_vec    = mid_shoulder - mid_hip
    vertical     = np.array([0.0, 0.0, -1.0])  # SportsPose: up = negative z
    cos = np.dot(trunk_vec, vertical) / (
        np.linalg.norm(trunk_vec) * np.linalg.norm(vertical) + 1e-8
    )
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def hip_symmetry(
    l_hip: np.ndarray,
    r_hip: np.ndarray,
    l_knee: np.ndarray,
    r_knee: np.ndarray,
) -> float:
    """
    Compute bilateral asymmetry in hip-to-knee vertical distance.

    Large asymmetry indicates pelvic drop, which increases contralateral ACL loading.

    Args:
        l_hip, r_hip:   Left and right hip coordinates.
        l_knee, r_knee: Left and right knee coordinates.

    Returns:
        Absolute difference in bilateral hip-knee vertical distances.
    """
    l_drop = abs(l_hip[2] - l_knee[2])
    r_drop = abs(r_hip[2] - r_knee[2])
    return abs(l_drop - r_drop)


def detect_critical_frame(arr: np.ndarray, activity: str) -> int:
    """
    Activity-aware critical frame detection.

    For jumps: the critical frame is the landing frame (minimum mean ankle height).
    For soccer/cutting: the critical frame is peak bilateral valgus.

    Args:
        arr:      Pose array of shape (n_frames, 17, 3).
        activity: Activity label ('jump' or 'soccer').

    Returns:
        Index of the critical frame.
    """
    if activity == "jump":
        avg_ankle_z = (
            arr[:, JOINTS["left_ankle"],  2] +
            arr[:, JOINTS["right_ankle"], 2]
        ) / 2.0
        return int(np.argmin(avg_ankle_z))
    else:
        valgus_combined = []
        for i in range(arr.shape[0]):
            lh = arr[i, JOINTS["left_hip"]];    lk = arr[i, JOINTS["left_knee"]]
            la = arr[i, JOINTS["left_ankle"]];  rh = arr[i, JOINTS["right_hip"]]
            rk = arr[i, JOINTS["right_knee"]];  ra = arr[i, JOINTS["right_ankle"]]
            valgus_combined.append(
                valgus_proxy(lh, lk, la) + valgus_proxy(rh, rk, ra)
            )
        return int(np.argmax(valgus_combined))


def extract_clip_features(npy_path: str, activity: str) -> Dict[str, float]:
    """
    Load a SportsPose .npy clip and compute a 33-feature biomechanical vector.

    Per-frame signals are smoothed with a 5-frame rolling mean before
    aggregation. Features include sequence statistics (min, max, mean, std),
    bilateral summaries, angular velocity, and activity-aware critical frame values.

    Args:
        npy_path: Path to the .npy pose array (shape: n_frames x 17 x 3).
        activity: Activity label for critical frame detection ('jump' or 'soccer').

    Returns:
        Dict mapping feature name -> scalar value.
    """
    arr      = np.load(npy_path)
    n_frames = arr.shape[0]

    l_flex, r_flex = [], []
    l_valg, r_valg = [], []
    trunk_leans    = []
    hip_syms       = []

    for i in range(n_frames):
        lh = arr[i, JOINTS["left_hip"]];    lk = arr[i, JOINTS["left_knee"]]
        la = arr[i, JOINTS["left_ankle"]];  rh = arr[i, JOINTS["right_hip"]]
        rk = arr[i, JOINTS["right_knee"]];  ra = arr[i, JOINTS["right_ankle"]]
        ls = arr[i, JOINTS["left_shoulder"]]; rs = arr[i, JOINTS["right_shoulder"]]

        l_flex.append(knee_flexion_conventional(lh, lk, la))
        r_flex.append(knee_flexion_conventional(rh, rk, ra))
        l_valg.append(valgus_proxy(lh, lk, la))
        r_valg.append(valgus_proxy(rh, rk, ra))
        trunk_leans.append(trunk_lean(ls, rs, lh, rh))
        hip_syms.append(hip_symmetry(lh, rh, lk, rk))

    l_flex_arr = np.array(l_flex)
    knee_angular_vel = np.abs(np.diff(l_flex_arr, prepend=l_flex_arr[0]))

    def smooth(x, w: int = 5) -> np.ndarray:
        return pd.Series(x).rolling(w, min_periods=1).mean().values

    l_flex      = smooth(l_flex)
    r_flex      = smooth(r_flex)
    l_valg      = smooth(l_valg)
    r_valg      = smooth(r_valg)
    trunk_leans = smooth(trunk_leans)
    hip_syms    = smooth(hip_syms)
    kav_smooth  = smooth(knee_angular_vel)

    cf = detect_critical_frame(arr, activity)

    return {
        "l_flex_min":   l_flex.min(),   "l_flex_max":   l_flex.max(),
        "l_flex_mean":  l_flex.mean(),  "l_flex_std":   l_flex.std(),
        "l_flex_range": l_flex.max() - l_flex.min(),
        "r_flex_min":   r_flex.min(),   "r_flex_max":   r_flex.max(),
        "r_flex_mean":  r_flex.mean(),  "r_flex_std":   r_flex.std(),
        "r_flex_range": r_flex.max() - r_flex.min(),
        "l_valg_max":   l_valg.max(),   "l_valg_mean":  l_valg.mean(),
        "l_valg_std":   l_valg.std(),
        "r_valg_max":   r_valg.max(),   "r_valg_mean":  r_valg.mean(),
        "r_valg_std":   r_valg.std(),
        "trunk_lean_max":  np.max(trunk_leans),
        "trunk_lean_mean": np.mean(trunk_leans),
        "trunk_lean_std":  np.std(trunk_leans),
        "hip_sym_max":  np.max(hip_syms),   "hip_sym_mean": np.mean(hip_syms),
        "min_flex_either":  min(l_flex.min(), r_flex.min()),
        "peak_valg_either": max(l_valg.max(), r_valg.max()),
        "flex_asymmetry":   abs(l_flex.mean() - r_flex.mean()),
        "valg_asymmetry":   abs(l_valg.mean() - r_valg.mean()),
        "knee_ang_vel_max":  kav_smooth.max(),
        "knee_ang_vel_mean": kav_smooth.mean(),
        "critical_l_flex":   l_flex[cf],   "critical_r_flex":   r_flex[cf],
        "critical_l_valg":   l_valg[cf],   "critical_r_valg":   r_valg[cf],
        "critical_min_flex": min(l_flex[cf], r_flex[cf]),
        "critical_peak_valg":max(l_valg[cf], r_valg[cf]),
        # Legacy aliases kept for label-compatibility
        "landing_min_flex":  min(l_flex[cf], r_flex[cf]),
        "landing_peak_valg": max(l_valg[cf], r_valg[cf]),
    }


def build_sportspose_dataset(clip_paths: list, extract_path: str) -> pd.DataFrame:
    """
    Process all SportsPose clips into a feature DataFrame.

    Args:
        clip_paths:   List of .npy paths from data_loader.find_sportspose_clips().
        extract_path: Root extract directory (used for path parsing).

    Returns:
        DataFrame with one row per clip and biomechanical features + metadata.
    """
    records = []
    failed  = 0
    for path in clip_paths:
        try:
            parts    = path.replace("\\", "/").split("/")
            activity = parts[-2]
            feats    = extract_clip_features(path, activity)
            feats["clip_id"]  = os.path.basename(path).replace(".npy", "")
            feats["subject"]  = parts[-3]
            feats["activity"] = activity
            feats["env"]      = parts[-4]
            feats["path"]     = path
            records.append(feats)
        except Exception as e:
            failed += 1
            print(f"  Failed: {path} — {e}")
    print(f"\nDataset built: {len(records)} clips, {failed} failed")
    return pd.DataFrame(records)


def assign_biomech_risk_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Assign binary biomechanical risk labels within each activity.

    High-risk = limited knee flexion (< FLEX_THRESHOLD) AND valgus above
    the 60th percentile of that activity. Both criteria required.
    Valgus threshold computed per-activity to account for movement differences.

    Args:
        df: Feature DataFrame from build_sportspose_dataset().

    Returns:
        DataFrame with label column (0 = low-risk, 1 = high-risk).
    """
    def _label_group(group: pd.DataFrame) -> pd.Series:
        valgus_thresh = group["peak_valg_either"].quantile(0.60)
        return group.apply(
            lambda row: int(
                row["landing_min_flex"] < FLEX_THRESHOLD
                and row["peak_valg_either"] > valgus_thresh
            ),
            axis=1,
        )

    df = df.copy()
    df["label"] = df.groupby("activity", group_keys=False).apply(_label_group)
    return df
