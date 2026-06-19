"""
Model 1 — Workload Branch of the ACL Injury Risk Prediction framework.

Trains Random Forest, Gradient Boosting, and Logistic Regression classifiers
on the SoccerMon physiological workload panel to predict 7-day injury risk.
Includes walk-forward cross-validation, SHAP explainability, player trajectory
visualization, model export, and an interactive Gradio demo.

Run as a script to execute the full pipeline end-to-end:
    python model1_workload.py --zip /path/to/subjective.zip
"""

import argparse
import warnings
from pathlib import Path

import joblib
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
warnings.filterwarnings("ignore")

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, precision_score, recall_score,
    roc_auc_score, roc_curve,
)
from sklearn.model_selection import TimeSeriesSplit, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from config import (
    FEATURES_M1, MODEL1_THRESHOLD, RANDOM_STATE, SMOTE_K_NEIGHBORS,
)
from data_loader import (
    build_panel, extract_soccermon, impute_soccermon, load_soccermon_raw,
)
from evaluate import (
    bootstrap_auc_comparison, plot_calibration_curve, plot_confusion_matrix,
    plot_precision_recall_curve, plot_roc_curve, plot_threshold_sensitivity,
    print_classification_report,
)
from features import build_model1_features

sns.set_style("whitegrid")

THRESHOLD = MODEL1_THRESHOLD


# ── Data preparation ─────────────────────────────────────────────────────────


def prepare_data(zip_path: str, extract_dir: str = "/tmp/soccermon") -> pd.DataFrame:
    """
    Run the full SoccerMon data preparation pipeline.

    Args:
        zip_path:    Path to subjective.zip.
        extract_dir: Destination for extraction.

    Returns:
        Feature-complete panel DataFrame sorted by date.
    """
    extract_soccermon(zip_path, extract_dir)
    dfs    = load_soccermon_raw(extract_dir)
    panel  = build_panel(dfs)
    panel  = impute_soccermon(panel)
    panel  = build_model1_features(panel)
    return panel.sort_values("date").reset_index(drop=True)


# ── Train / test split and SMOTE ─────────────────────────────────────────────


def chronological_split(df: pd.DataFrame, train_frac: float = 0.8):
    """
    Chronological 80/20 split (sort by date only, not by player).

    Returns X_train, X_test, y_train, y_test, split_idx.
    """
    X = df[FEATURES_M1].values
    y = df["injury_next_7d"].values
    split_idx = int(len(X) * train_frac)
    return X[:split_idx], X[split_idx:], y[:split_idx], y[split_idx:], split_idx


def apply_smote(
    X_train: np.ndarray, y_train: np.ndarray
) -> tuple:
    """
    Apply SMOTE to balance the training set.

    Adjusts k_neighbors automatically when the minority class is very small.

    Returns:
        X_resampled, y_resampled.
    """
    k = min(SMOTE_K_NEIGHBORS, int(y_train.sum()) - 1)
    smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=k)
    return smote.fit_resample(X_train, y_train)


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
        Tuple of (rf, gb, lr, scaler) — scaler fitted on X_train_res for LR.
    """
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=10,
        class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1,
    )
    rf.fit(X_train_res, y_train_res)
    print("Random Forest trained")

    gb = GradientBoostingClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05,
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

    Args:
        rf, gb, lr: Trained classifiers.
        scaler:     StandardScaler fitted on training data (for LR).
        X_test:     Test features.
        y_test:     Test labels.
        out_dir:    Directory for saved plots.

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

    # Bootstrap AUC comparison
    comparisons = [
        ("RF vs GB",  rf_probs, gb_probs),
        ("RF vs LR",  rf_probs, lr_probs),
        ("GB vs LR",  gb_probs, lr_probs),
    ]
    print("\n" + "="*60)
    print("MODEL 1 — BOOTSTRAP AUC COMPARISON")
    print("="*60)
    for name, p1, p2 in comparisons:
        diff, p, ci_lo, ci_hi = bootstrap_auc_comparison(
            y_test, p1, p2, random_state=RANDOM_STATE)
        sig = "Significant" if p < 0.05 else "Not significant"
        print(f"\n{name}: diff={diff:.4f}  95%CI=[{ci_lo:.4f},{ci_hi:.4f}]  "
              f"p={p:.4f}  ({sig})")

    # Plots
    prob_dict = {
        "Random Forest":       (rf_probs, "#1565C0"),
        "Gradient Boosting":   (gb_probs, "#2E7D32"),
        "Logistic Regression": (lr_probs, "#C62828"),
    }
    plot_roc_curve(y_test, prob_dict, "ROC — Model 1",
                   save_path=f"{out_dir}/model1_roc.png")
    plot_precision_recall_curve(y_test, prob_dict, "PR — Model 1",
                                save_path=f"{out_dir}/model1_pr.png")
    plot_confusion_matrix(y_test, (rf_probs >= THRESHOLD).astype(int),
                          f"Confusion Matrix — RF (t={THRESHOLD})",
                          save_path=f"{out_dir}/model1_cm.png")
    plot_threshold_sensitivity(y_test, rf_probs, "Threshold Sensitivity — RF",
                               marked_threshold=THRESHOLD,
                               save_path=f"{out_dir}/model1_threshold.png")
    plot_calibration_curve(y_test,
                           {"Random Forest": rf_probs,
                            "Gradient Boosting": gb_probs,
                            "Logistic Regression": lr_probs},
                           "Calibration — Model 1",
                           save_path=f"{out_dir}/model1_calibration.png")
    return rf_probs, gb_probs, lr_probs


# ── Cross-validation ──────────────────────────────────────────────────────────


def run_cross_validation(
    X: np.ndarray, y: np.ndarray
) -> tuple:
    """
    Run stratified 5-fold and walk-forward (TimeSeriesSplit) cross-validation.

    Uses an ImbPipeline with SMOTE inside each fold to prevent leakage.

    Returns:
        (cv_scores, ts_valid) — arrays of fold AUC scores.
    """
    k = min(SMOTE_K_NEIGHBORS, int(y.sum()) - 1)
    pipe = ImbPipeline([
        ("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=k)),
        ("rf",    RandomForestClassifier(
                      n_estimators=300, max_depth=8, min_samples_leaf=10,
                      class_weight="balanced", random_state=RANDOM_STATE,
                      n_jobs=-1)),
    ])

    cv_strat  = StratifiedKFold(n_splits=5, shuffle=False)
    cv_scores = cross_val_score(pipe, X, y, cv=cv_strat,
                                scoring="roc_auc", n_jobs=-1)
    print(f"Stratified 5-Fold CV AUC : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    cv_ts    = TimeSeriesSplit(n_splits=5)
    ts_raw   = cross_val_score(pipe, X, y, cv=cv_ts,
                               scoring="roc_auc", n_jobs=-1)
    ts_valid = ts_raw[~np.isnan(ts_raw)]
    print(f"Walk-Forward CV AUC      : {ts_valid.mean():.4f} ± {ts_valid.std():.4f} "
          f"({len(ts_valid)}/5 valid folds)")

    return cv_scores, ts_valid


# ── Permutation importance ────────────────────────────────────────────────────


def run_permutation_importance(
    rf,
    X_test: np.ndarray,
    y_test: np.ndarray,
    out_dir: str = ".",
) -> pd.DataFrame:
    """
    Compute and plot permutation importance for the RF model.

    Args:
        rf:      Fitted RandomForestClassifier.
        X_test:  Test feature matrix.
        y_test:  Test labels.
        out_dir: Directory for saved plot.

    Returns:
        DataFrame sorted by importance_mean descending.
    """
    perm = permutation_importance(
        rf, X_test, y_test,
        n_repeats=30, random_state=RANDOM_STATE,
        scoring="roc_auc", n_jobs=-1,
    )
    perm_df = pd.DataFrame({
        "feature":         FEATURES_M1,
        "importance_mean": perm.importances_mean,
        "importance_std":  perm.importances_std,
    }).sort_values("importance_mean", ascending=False)

    top = perm_df.head(15).sort_values("importance_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top["feature"], top["importance_mean"],
            xerr=top["importance_std"], alpha=0.8)
    ax.set(xlabel="Decrease in ROC-AUC after Permutation",
           title="Permutation Importance — Model 1 RF")
    plt.tight_layout()
    fig.savefig(f"{out_dir}/model1_permutation.png", dpi=150, bbox_inches="tight")
    plt.show()
    return perm_df


# ── Risk score export ─────────────────────────────────────────────────────────


def export_risk_scores(
    rf, df_sorted: pd.DataFrame, out_dir: str = "."
) -> None:
    """
    Attach workload_risk_score to the panel and export to CSV + pkl files.

    Args:
        rf:        Fitted RandomForestClassifier (primary Model 1 model).
        df_sorted: Feature-complete panel sorted by date.
        out_dir:   Destination directory.
    """
    df_sorted = df_sorted.copy()
    df_sorted["workload_risk_score"] = rf.predict_proba(
        df_sorted[FEATURES_M1].values)[:, 1]

    export = df_sorted[[
        "player_id", "date", "workload_risk_score",
        "injury_next_7d", "injury_next_14d",
    ]].copy()
    export.to_csv(f"{out_dir}/model1_risk_scores.csv", index=False)
    print(f"Saved: {out_dir}/model1_risk_scores.csv")


# ── Player trajectory plots ───────────────────────────────────────────────────


def plot_player_trajectories(
    df_sorted: pd.DataFrame, n_players: int = 3, out_dir: str = "."
) -> None:
    """
    Plot workload risk score over time for injured players.

    Marks actual injury events and shades 7-day high-risk windows.

    Args:
        df_sorted:  Panel with workload_risk_score already attached.
        n_players:  Number of players to show.
        out_dir:    Directory for saved plot.
    """
    injured_players = (
        df_sorted[df_sorted["injury"] == 1]["player_id"]
        .value_counts().head(n_players).index.tolist()
    )
    if not injured_players:
        print("No injured players found.")
        return

    fig, axes = plt.subplots(len(injured_players), 1,
                             figsize=(16, 4 * len(injured_players)), sharex=True)
    if len(injured_players) == 1:
        axes = [axes]
    fig.suptitle("Individual Player Risk Trajectories — Model 1",
                 fontsize=14, fontweight="bold")

    for ax, pid in zip(axes, injured_players):
        player = df_sorted[df_sorted["player_id"] == pid].sort_values("date")
        ax.plot(player["date"], player["workload_risk_score"], lw=1.5, alpha=0.8,
                label="Workload Risk Score")
        ax.axhline(THRESHOLD, linestyle="--", lw=1, alpha=0.6,
                   label=f"Threshold = {THRESHOLD}")
        injuries = player[player["injury"] == 1]
        ax.scatter(injuries["date"], injuries["workload_risk_score"],
                   s=100, zorder=5, marker="X", label="Injury Event")
        for _, row in player[player["injury_next_7d"] == 1].iterrows():
            ax.axvspan(row["date"], row["date"] + pd.Timedelta(days=1), alpha=0.05)
        short_id = str(pid).split("-")[-1][:8]
        ax.set_ylabel("Risk Score")
        ax.set_title(f"Player ...{short_id}", fontsize=10)
        ax.legend(fontsize=7, loc="upper right")
        ax.set_ylim(0, 1)

    axes[-1].set_xlabel("Date")
    plt.tight_layout()
    fig.savefig(f"{out_dir}/model1_trajectories.png", dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved: {out_dir}/model1_trajectories.png")


# ── Gradio demo ───────────────────────────────────────────────────────────────


def launch_gradio_demo(rf, X: np.ndarray) -> None:
    """
    Launch an interactive Gradio demo for real-time risk score prediction.

    Uses dataset median values as defaults so the demo starts at a
    realistic baseline rather than zero for all features.

    Args:
        rf: Fitted RandomForestClassifier.
        X:  Full feature matrix (used to compute median baseline).
    """
    import gradio as gr

    feature_medians = pd.DataFrame(X, columns=FEATURES_M1).median()

    def predict_risk(daily_load, acwr, fatigue, stress, sleep_quality,
                     soreness, mood):
        features = feature_medians.copy()
        updates = {
            "daily_load": daily_load, "acwr": acwr,
            "fatigue": fatigue, "stress": stress,
            "sleep_quality": sleep_quality, "soreness": soreness, "mood": mood,
        }
        for k, v in updates.items():
            if k in FEATURES_M1:
                features[k] = v
        if "wellness_composite" in FEATURES_M1:
            features["wellness_composite"] = (
                fatigue + stress + soreness - mood - sleep_quality
            )
        score = rf.predict_proba(
            pd.DataFrame([features], columns=FEATURES_M1))[0, 1]
        level = "HIGH RISK" if score >= THRESHOLD else "LOW RISK"
        return f"{level}\nRisk Score: {score:.3f}"

    demo = gr.Interface(
        fn=predict_risk,
        inputs=[
            gr.Slider(0, 1500, value=400, step=10, label="Daily Load (sRPE)"),
            gr.Slider(0, 3,    value=1.0, step=0.1, label="ACWR"),
            gr.Slider(1, 7,    value=3,   step=1,   label="Fatigue (1-7)"),
            gr.Slider(1, 7,    value=3,   step=1,   label="Stress (1-7)"),
            gr.Slider(1, 7,    value=5,   step=1,   label="Sleep Quality (1-7)"),
            gr.Slider(1, 5,    value=2,   step=1,   label="Soreness (1-5)"),
            gr.Slider(1, 5,    value=4,   step=1,   label="Mood (1-5)"),
        ],
        outputs="text",
        title="ACL Injury Risk Predictor — Model 1",
        description=(
            "Adjust athlete workload and wellness inputs to see the predicted "
            "injury risk score in real time."
        ),
    )
    demo.launch()


# ── Main pipeline ─────────────────────────────────────────────────────────────


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Model 1 — Workload Branch ACL injury risk pipeline"
    )
    parser.add_argument("--zip", required=True,
                        help="Path to SoccerMon subjective.zip")
    parser.add_argument("--extract-dir", default="/tmp/soccermon",
                        help="Extraction directory")
    parser.add_argument("--out-dir", default=".",
                        help="Directory for plots and model files")
    parser.add_argument("--demo", action="store_true",
                        help="Launch Gradio demo after training")
    args = parser.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    print("=== Step 1: Data preparation ===")
    df_sorted = prepare_data(args.zip, args.extract_dir)
    print(f"Panel shape: {df_sorted.shape}")

    print("\n=== Step 2: Train/test split + SMOTE ===")
    X_train, X_test, y_train, y_test, split_idx = chronological_split(df_sorted)
    X_train_res, y_train_res = apply_smote(X_train, y_train)
    print(f"After SMOTE: {pd.Series(y_train_res).value_counts().to_dict()}")

    print("\n=== Step 3: Model training ===")
    rf, gb, lr, scaler = train_all_models(X_train_res, y_train_res)

    print("\n=== Step 4: Evaluation ===")
    rf_probs, gb_probs, lr_probs = evaluate_all(
        rf, gb, lr, scaler, X_test, y_test, args.out_dir)

    print("\n=== Step 5: Cross-validation ===")
    X = df_sorted[FEATURES_M1].values
    y = df_sorted["injury_next_7d"].values
    cv_scores, ts_valid = run_cross_validation(X, y)

    print("\n=== Step 6: Permutation importance ===")
    run_permutation_importance(rf, X_test, y_test, args.out_dir)

    print("\n=== Step 7: Risk score export ===")
    export_risk_scores(rf, df_sorted, args.out_dir)
    joblib.dump(rf,     f"{args.out_dir}/model1_rf.pkl")
    joblib.dump(gb,     f"{args.out_dir}/model1_gb.pkl")
    joblib.dump(scaler, f"{args.out_dir}/model1_scaler.pkl")
    print("Models saved.")

    print("\n=== Step 8: Player trajectories ===")
    df_sorted["workload_risk_score"] = rf.predict_proba(
        df_sorted[FEATURES_M1].values)[:, 1]
    plot_player_trajectories(df_sorted, out_dir=args.out_dir)

    if args.demo:
        print("\n=== Launching Gradio demo ===")
        launch_gradio_demo(rf, X)
