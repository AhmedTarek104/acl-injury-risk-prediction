"""
Data loading utilities for Model 1 (SoccerMon) and Model 2 (SportsPose).
Handles zip extraction, wide-to-long reshaping, panel merging,
and missing value imputation for both datasets.
"""

import glob
import zipfile
from typing import Dict, List

import numpy as np
import pandas as pd

from config import WELLNESS_COLS


# ── SoccerMon ────────────────────────────────────────────────────────────────


def extract_soccermon(zip_path: str, extract_dir: str) -> None:
    """Extract the SoccerMon zip archive to extract_dir."""
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(extract_dir)
    print(f"Extraction complete: {zip_path} -> {extract_dir}")


def load_soccermon_raw(extract_dir: str) -> Dict[str, pd.DataFrame]:
    """
    Load all SoccerMon CSV files into a dict of DataFrames.

    Args:
        extract_dir: Root directory of the extracted SoccerMon archive.

    Returns:
        Dict mapping table name -> DataFrame (columns lowercased).
    """
    tl  = f"{extract_dir}/subjective/training-load"
    wel = f"{extract_dir}/subjective/wellness"
    inj = f"{extract_dir}/subjective/injury"

    dfs = {
        "daily_load": pd.read_csv(f"{tl}/daily_load.csv"),
        "acwr":       pd.read_csv(f"{tl}/acwr.csv"),
        "atl":        pd.read_csv(f"{tl}/atl.csv"),
        "ctl28":      pd.read_csv(f"{tl}/ctl28.csv"),
        "strain":     pd.read_csv(f"{tl}/strain.csv"),
        "monotony":   pd.read_csv(f"{tl}/monotony.csv"),
        "fatigue":    pd.read_csv(f"{wel}/fatigue.csv"),
        "stress":     pd.read_csv(f"{wel}/stress.csv"),
        "sleep":      pd.read_csv(f"{wel}/sleep_quality.csv"),
        "soreness":   pd.read_csv(f"{wel}/soreness.csv"),
        "mood":       pd.read_csv(f"{wel}/mood.csv"),
        "injury":     pd.read_csv(f"{inj}/injury.csv"),
    }
    for df in dfs.values():
        df.columns = df.columns.str.lower()
    return dfs


def wide_to_long(df: pd.DataFrame, value_name: str) -> pd.DataFrame:
    """
    Reshape a wide-format SoccerMon table to long (tidy) format.

    SoccerMon stores each metric as rows=dates, columns=player_ids.
    This melts to (date, player_id, value_name).

    Args:
        df:         Wide-format DataFrame (first column = date).
        value_name: Name for the melted value column.

    Returns:
        Long-format DataFrame with columns [date, player_id, value_name].
    """
    df = df.copy()
    df = df.rename(columns={df.columns[0]: "date"})
    long = df.melt(id_vars=["date"], var_name="player_id", value_name=value_name)
    long["date"]      = pd.to_datetime(long["date"], dayfirst=True, errors="coerce")
    long["player_id"] = long["player_id"].astype(str).str.lower()
    return long


def build_panel(dfs: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Merge all SoccerMon long-format tables into a single player-day panel.

    Injury table has a different structure (player_name + timestamp columns)
    and is handled separately before merging.

    Args:
        dfs: Dict from load_soccermon_raw().

    Returns:
        Panel DataFrame sorted by (player_id, date).
    """
    merge_map = {
        "acwr":     "acwr",
        "fatigue":  "fatigue",
        "stress":   "stress",
        "sleep":    "sleep_quality",
        "atl":      "atl",
        "ctl28":    "ctl28",
        "strain":   "strain",
        "monotony": "monotony",
        "soreness": "soreness",
        "mood":     "mood",
    }

    panel = wide_to_long(dfs["daily_load"], "daily_load")
    for key, col_name in merge_map.items():
        panel = panel.merge(wide_to_long(dfs[key], col_name),
                            on=["player_id", "date"], how="left")

    injury_long = dfs["injury"].rename(
        columns={"player_name": "player_id", "timestamp": "date"}
    ).copy()
    injury_long["date"]      = pd.to_datetime(injury_long["date"], dayfirst=True, errors="coerce")
    injury_long["player_id"] = injury_long["player_id"].astype(str).str.lower()
    injury_long["injury"]    = 1
    injury_long = injury_long[["player_id", "date", "injury"]].drop_duplicates()

    panel = panel.merge(injury_long, on=["player_id", "date"], how="left")
    panel["injury"] = panel["injury"].fillna(0).astype(int)
    panel = panel.dropna(subset=["date", "daily_load"])
    panel = panel.sort_values(["player_id", "date"]).reset_index(drop=True)
    return panel


def impute_soccermon(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing values in the SoccerMon panel.

    Strategy:
    - Wellness cols: save missingness indicator before imputing, then
      forward-fill within each player (max 7 days), then global median fallback.
    - Load variables (acwr, atl, ctl28, strain, monotony): fill 0 on rest days.

    Args:
        df: Merged panel from build_panel().

    Returns:
        DataFrame with no missing values in workload/wellness columns.
    """
    df = df.copy()

    for col in WELLNESS_COLS:
        df[f"{col}_observed"] = (~df[col].isna()).astype(int)

    df[WELLNESS_COLS] = (
        df.groupby("player_id")[WELLNESS_COLS]
          .transform(lambda x: x.ffill(limit=7))
    )
    for col in WELLNESS_COLS:
        df[col] = df[col].fillna(df[col].median())

    for col in ["acwr", "atl", "ctl28", "strain", "monotony"]:
        df[col] = df[col].fillna(0)

    return df


# ── SportsPose ────────────────────────────────────────────────────────────────


def extract_sportspose(zip_path: str, extract_path: str) -> None:
    """Extract the SportsPose zip archive to extract_path."""
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(extract_path)
    print(f"Extraction complete: {zip_path} -> {extract_path}")


def find_sportspose_clips(extract_path: str, activities: List[str]) -> List[str]:
    """
    Discover SportsPose .npy clip paths for the given activity labels.

    Args:
        extract_path: Root directory of extracted SportsPose archive.
        activities:   Activity names to include (e.g. ['jump', 'soccer']).

    Returns:
        List of .npy file paths (timing files excluded).
    """
    all_clips = [f for f in glob.glob(f"{extract_path}/data/*/*/*/*.npy")
                 if "timing" not in f]
    return [f for f in all_clips
            if any(f"/{a}/" in f for a in activities)]
