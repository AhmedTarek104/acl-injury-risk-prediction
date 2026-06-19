"""
Configuration for the ACL Injury Risk Prediction framework.
All constants, paths, random seeds, thresholds, and hyperparameters live here.
"""

# ── General ───────────────────────────────────────────────────────────────────
RANDOM_STATE: int = 42

# ── Data paths ────────────────────────────────────────────────────────────────
MODEL1_DATA_PATH: str = "data/soccermon/"
MODEL2_DATA_PATH: str = "data/sportspose/"

# ── Model 1 — Workload Branch ─────────────────────────────────────────────────
MODEL1_THRESHOLD: float = 0.35
INJURY_WINDOW_DAYS: int = 7

# ── Model 2 — Biomechanical Branch ───────────────────────────────────────────
MODEL2_THRESHOLD: float = 0.40
FLEX_THRESHOLD: float = 45.0  # Hewett et al. (2005) — limited flexion at landing

# ── Model 3 — Fusion ─────────────────────────────────────────────────────────
MODEL3_THRESHOLD: float = 0.40
N_FUSION_SAMPLES: int = 5000
FUSION_LABEL_PERCENTILE: int = 55  # percentile threshold for balanced fusion labels
FUSION_NOISE_STD: float = 0.08

# ── SMOTE ─────────────────────────────────────────────────────────────────────
SMOTE_STRATEGY: str = "auto"
SMOTE_K_NEIGHBORS: int = 5

# ── COCO 17-joint skeleton indices ───────────────────────────────────────────
JOINTS: dict = {
    "nose": 0, "left_eye": 1, "right_eye": 2,
    "left_ear": 3, "right_ear": 4,
    "left_shoulder": 5, "right_shoulder": 6,
    "left_elbow": 7, "right_elbow": 8,
    "left_wrist": 9, "right_wrist": 10,
    "left_hip": 11, "right_hip": 12,
    "left_knee": 13, "right_knee": 14,
    "left_ankle": 15, "right_ankle": 16,
}

# ── Wellness column names ─────────────────────────────────────────────────────
WELLNESS_COLS: list = ["fatigue", "stress", "sleep_quality", "soreness", "mood"]

# ── Model 1 feature list (36 features) ───────────────────────────────────────
FEATURES_M1: list = [
    # Original workload
    "daily_load", "acwr", "acwr_high", "acwr_zone",
    "load_3d_avg", "load_7d_avg", "load_7d_std",
    "load_change", "acwr_7d_avg",
    # New workload
    "atl", "ctl28", "strain", "monotony",
    "atl_ctl28_ratio", "strain_7d_avg", "monotony_7d_avg",
    # Original wellness
    "fatigue", "stress", "sleep_quality",
    "fatigue_3d_avg", "stress_3d_avg", "sleep_3d_avg",
    "fatigue_change", "stress_change",
    # New wellness
    "soreness", "mood",
    "soreness_3d_avg", "mood_3d_avg", "soreness_change",
    # Missingness indicators
    "fatigue_observed", "stress_observed", "sleep_quality_observed",
    "soreness_observed", "mood_observed",
    # Composite & re-injury
    "wellness_composite", "days_since_injury",
]

# ── Model 2 feature list (33 features) ───────────────────────────────────────
FEATURES_M2: list = [
    # Left knee flexion
    "l_flex_min", "l_flex_max", "l_flex_mean", "l_flex_std", "l_flex_range",
    # Right knee flexion
    "r_flex_min", "r_flex_max", "r_flex_mean", "r_flex_std", "r_flex_range",
    # Valgus
    "l_valg_max", "l_valg_mean", "l_valg_std",
    "r_valg_max", "r_valg_mean", "r_valg_std",
    # Trunk & hip
    "trunk_lean_max", "trunk_lean_mean", "trunk_lean_std",
    "hip_sym_max", "hip_sym_mean",
    # Bilateral summary
    "min_flex_either", "peak_valg_either",
    "flex_asymmetry", "valg_asymmetry",
    # Angular velocity
    "knee_ang_vel_max", "knee_ang_vel_mean",
    # Critical frame
    "critical_l_flex", "critical_r_flex",
    "critical_l_valg", "critical_r_valg",
    "critical_min_flex", "critical_peak_valg",
]

# ── Model 3 fusion features (7 features) ─────────────────────────────────────
FUSION_FEATURES: list = [
    "workload_risk_score", "biomech_risk_score",
    "score_product", "score_max", "score_mean",
    "score_diff", "both_elevated",
]
