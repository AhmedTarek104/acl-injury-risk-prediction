"""
Model 2 — Biomechanical Branch of the ACL Injury Risk Prediction framework.

Trains Random Forest, Gradient Boosting, and Logistic Regression classifiers
on SportsPose joint-angle features to classify biomechanical ACL injury risk.
Includes Leave-One-Subject-Out (LOSO) cross-validation, SHAP explainability,
and per-clip risk score export.

Run as a script to execute the full pipeline end-to-end:
    python model2_biomechanical.py --zip /path/to/data.zip
"""

import argparse
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
warnings.filterwarnings("ignore")

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import (
    LeaveOneGroupOut, StratifiedKFold, cross_val_score, train_test_split,
)
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from config import FEATURES_M2, MODEL2_THRESHOLD, RANDOM_STATE, SMOTE_K_NEIGHBORS
from data_loader import extract_sportspose, find_sportspose_clips
from evaluate import (
    bootstrap_auc_comparison, plot_calibration_curve, plot_confusion_matrix,
    plot_precision_recall_curve, plot_roc_curve, plot_threshold_sensitivity,
    print_classification_report,
)
from features import assign_biomech_risk_labels, build_sportspose_dataset

sns.set_style("whitegrid")

THRESHOLD         = MODEL2_THRESHOLD
TARGET_ACTIVITIES = ["jump", "soccer"]


# ── Data preparation ─────────────────────────────────────────────────────────


def prepare_data(zip_path: str, extract_path: str = "/tmp/sportspose") -> pd.DataFrame:
    """
    Run the full SportsPose data preparation pipeline.

    Args:
        zip_path:     Path to data.zip.
        extract_path: Destination for extraction.

    Returns:
        Labelled feature DataFrame with one row per clip.
    """
    extract_sportspose(zip_path, extract_path)
    clip_paths = find_sportspose_clips(extract_path, TARGET_ACTIVITIES)
    print(f"Found {len(clip_paths)} clips")
    df = build_sportspose_dataset(clip_paths, extract_path)
    df = assign_biomech_risk_labels(df)
    return df


# ── Train / test split and SMOTE ─────────────────────────────────────────────


def stratified_split(df: pd.DataFrame):
    """
    Stratified 80/20 split using a combined activity+label stratification key.

    Prevents activity imbalance from driving train/test class differences.

    Returns:
        X_train, X_test, y_train, y_test, groups (subject array for LOSO).
    """
    df = df.copy()
    df["strat_key"] = df["activity"] + "_" + df["label"].astype(str)

    X      = df[FEATURES_M2].values
    y      = df["label"].values
    groups = df["subject"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        stratify=df["strat_key"].values,
        random_state=RANDOM_STATE,
    )
    return X_train, X_test, y_train, y_test, groups


def apply_smote(X_train: np.ndarray, y_train: np.ndarray) -> tuple:
    """
    Apply SMOTE with k_neighbors adjusted for small minority classes.

    Returns:
        X_resampled, y_resampled.
    """
    k = min(SMOTE_K_NEIGHBORS, int(y_train.sum()) - 1)
    smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=k)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    print(f"SMOTE (k={k}): {pd.Series(y_train).value_counts().to_dict()} "
          f"-> {pd.Series(y_res).value_counts().to_dict()}")
    return X_res, y_res


# ── Model training ────────────────────────────────────────────────────────────


def train_all_models(
    X_train_res: np.ndarray, y_train_res: np.ndarray
) -> tuple:
    """
    Train Random Forest, Gradient Boosting, and Logistic Regression.

    Args:
        X_train_res: SMOTE-resampled training features.
        y_train_res: SMOTE-resampled training labels.

    Returns:
        Tuple of (rf, gb, lr, scaler).
    """
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=6, min_samples_leaf=5,
        class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1,
    )
    rf.fit(X_train_res, y_train_res)
    print("Random Forest trained")

    gb = GradientBoostingClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05,
        subsample=0.8, random_state=RANDOM_STATE,
    )
    gb.fit(X_train_res, y_train_res)
    print("Gradient Boosting trained")

    scaler     = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train_res)
    lr = LogisticRegression(
        class_weight="balanced", max_iter=500, random_state=RANDOM_STATE,
    )
    lr.fit(X_train_sc, y_train_res)
    print("Logistic Regression trained")

    return rf, gb, lr, scaler


# ── Evaluation ───────────────────────────────────────────────────────────────


def evaluate_all(
    rf, gb, lr, scaler,
    X_test: np.ndarray, y_test: np.ndarray,
    out_dir: str = ".",
) -> tuple:
    """
    Evaluate all three models and save diagnostic plots.

    Returns:
        Tuple of (rf_probs, gb_probs, lr_probs).
    """
    X_test_sc = scaler.transform(X_test)

    rf_probs = print_classification_report(
        "Random Forest", rf, X_test, y_test, THRESHOLD)
    gb_probs = print_classification_report(
        "Gradient Boosting", gb, X_test, y_test, THRESHOLD)
    lr_probs = print_classification_report(
        "Logistic Regression", lr, X_test, y_test, THRESHOLD,
        X_scaled=X_test_sc)

    # Bootstrap AUC comparisons
    comparisons = [
        ("RF vs GB",  rf_probs, gb_probs),
        ("RF vs LR",  rf_probs, lr_probs),
        ("GB vs LR",  gb_probs, lr_probs),
    ]
    print("\n" + "="*60)
    print("MODEL 2 — BOOTSTRAP AUC COMPARISON")
    print("="*60)
    for name, p1, p2 in comparisons:
        diff, p, ci_lo, ci_hi = bootstrap_auc_comparison(
            y_test, p1, p2, random_state=RANDOM_STATE)
        sig = "Significant" if p < 0.05 else "Not significant"
        print(f"\n{name}: diff={diff:.4f}  95%CI=[{ci_lo:.4f},{ci_hi:.4f}]  "
              f"p={p:.4f}  ({sig})")

    prob_dict = {
        "Random Forest":       (rf_probs, "#1565C0"),
        "Gradient Boosting":   (gb_probs, "#2E7D32"),
        "Logistic Regression": (lr_probs, "#C62828"),
    }
    plot_roc_curve(y_test, prob_dict, "ROC — Model 2",
                   save_path=f"{out_dir}/model2_roc.png")
    plot_precision_recall_curve(y_test, prob_dict, "PR — Model 2",
                                save_path=f"{out_dir}/model2_pr.png")
    plot_confusion_matrix(y_test, (rf_probs >= THRESHOLD).astype(int),
                          f"Confusion Matrix — RF (t={THRESHOLD})",
                          save_path=f"{out_dir}/model2_cm.png")
    plot_threshold_sensitivity(y_test, rf_probs, "Threshold Sensitivity — RF",
                               marked_threshold=THRESHOLD,
                               save_path=f"{out_dir}/model2_threshold.png")
    plot_calibration_curve(y_test,
                           {"Random Forest": rf_probs,
                            "Gradient Boosting": gb_probs,
                            "Logistic Regression": lr_probs},
                           "Calibration — Model 2",
                           n_bins=6,
                           save_path=f"{out_dir}/model2_calibration.png")
    return rf_probs, gb_probs, lr_probs


# ── Cross-validation ──────────────────────────────────────────────────────────


def run_cross_validation(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray
) -> tuple:
    """
    Run stratified 5-fold and Leave-One-Subject-Out cross-validation.

    LOSO-CV is the biomechanics gold standard: tests generalization to
    completely unseen individuals.

    Args:
        X:      Full feature matrix.
        y:      Labels.
        groups: Subject identifiers for LOSO grouping.

    Returns:
        (cv_scores, loso_valid) — arrays of fold AUC scores.
    """
    k = min(SMOTE_K_NEIGHBORS, int(y.sum()) - 1)
    pipe = ImbPipeline([
        ("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=k)),
        ("rf",    RandomForestClassifier(
                      n_estimators=300, max_depth=6, min_samples_leaf=5,
                      class_weight="balanced", random_state=RANDOM_STATE,
                      n_jobs=-1)),
    ])

    cv_strat  = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(pipe, X, y, cv=cv_strat,
                                scoring="roc_auc", n_jobs=-1)
    print(f"Stratified 5-Fold CV AUC : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    logo         = LeaveOneGroupOut()
    loso_scores  = cross_val_score(pipe, X, y, cv=logo, groups=groups,
                                   scoring="roc_auc", n_jobs=-1)
    loso_valid   = loso_scores[~np.isnan(loso_scores)]
    print(f"LOSO-CV AUC              : {loso_valid.mean():.4f} ± {loso_valid.std():.4f} "
          f"({len(loso_valid)}/24 subjects)")

    return cv_scores, loso_valid


# ── Risk score export ─────────────────────────────────────────────────────────


def export_risk_scores(rf, df: pd.DataFrame, out_dir: str = ".") -> None:
    """
    Attach biomech_risk_score to the dataset and export to CSV + pkl.

    Args:
        rf:      Fitted RandomForestClassifier.
        df:      SportsPose feature DataFrame with FEATURES_M2 columns.
        out_dir: Destination directory.
    """
    df = df.copy()
    df["biomech_risk_score"] = rf.predict_proba(df[FEATURES_M2].values)[:, 1]

    export = df[[
        "clip_id", "subject", "activity", "env",
        "biomech_risk_score", "label",
        "landing_min_flex", "peak_valg_either",
        "critical_min_flex", "critical_peak_valg",
    ]].copy()
    export.to_csv(f"{out_dir}/model2_risk_scores.csv", index=False)
    print(f"Saved: {out_dir}/model2_risk_scores.csv")
    print(df["biomech_risk_score"].describe().round(4))


# ── Main pipeline ─────────────────────────────────────────────────────────────


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Model 2 — Biomechanical Branch ACL injury risk pipeline"
    )
    parser.add_argument("--zip", required=True,
                        help="Path to SportsPose data.zip")
    parser.add_argument("--extract-dir", default="/tmp/sportspose",
                        help="Extraction directory")
    parser.add_argument("--out-dir", default=".",
                        help="Directory for plots and model files")
    args = parser.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    print("=== Step 1: Data preparation ===")
    df = prepare_data(args.zip, args.extract_dir)
    print(f"Dataset shape: {df.shape}")
    print(df["label"].value_counts())

    print("\n=== Step 2: Train/test split + SMOTE ===")
    X_train, X_test, y_train, y_test, groups = stratified_split(df)
    X_train_res, y_train_res = apply_smote(X_train, y_train)

    print("\n=== Step 3: Model training ===")
    rf, gb, lr, scaler = train_all_models(X_train_res, y_train_res)

    print("\n=== Step 4: Evaluation ===")
    rf_probs, gb_probs, lr_probs = evaluate_all(
        rf, gb, lr, scaler, X_test, y_test, args.out_dir)

    print("\n=== Step 5: Cross-validation ===")
    X = df[FEATURES_M2].values
    y = df["label"].values
    cv_scores, loso_valid = run_cross_validation(X, y, groups)

    print("\n=== Step 6: Risk score export ===")
    export_risk_scores(rf, df, args.out_dir)
    joblib.dump(rf,     f"{args.out_dir}/model2_rf.pkl")
    joblib.dump(gb,     f"{args.out_dir}/model2_gb.pkl")
    joblib.dump(scaler, f"{args.out_dir}/model2_scaler.pkl")
    print("Models saved.")
