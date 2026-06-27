"""
Process-stage domain features.

SECOM's 590 raw signals are anonymised, but they carry hidden process structure:
sensors belonging to the same manufacturing step are recorded together, so they
share the same *missing-value pattern* (they go missing as a block when that
step's measurement batch wasn't captured). Published work on SECOM exploits
exactly this, segmenting the signals into process stages by their periodic
missing-value distribution.

This module turns that domain insight into features:
  1. Group raw signals into process stages by their missing-value signature.
  2. Summarise each stage per wafer run (mean / std / min / max / range).

The result is a compact, physically-motivated feature set that encodes
"how did each process stage behave on this run" instead of 590 anonymous
sensor readings. We then compare it against the raw features (see
compare_features.py) to test whether domain structure actually helps.
"""

import numpy as np
import pandas as pd


def _feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Drop Time / label, coerce to numeric — features only, NaNs preserved."""
    X = df.drop(columns=["Time", "Pass/Fail"], errors="ignore")
    return X.apply(pd.to_numeric, errors="coerce")


def assign_stages(X_df: pd.DataFrame, min_stage_size: int = 3) -> dict:
    """
    Group feature columns into process stages by their missing-value signature.

    Two sensors are assigned to the same stage if they are missing on exactly
    the same set of wafer runs. Stages smaller than `min_stage_size` are merged
    into a single 'misc' stage so we don't create dozens of singletons.

    Returns
    -------
    stages : dict[str, list[str]]   stage_name -> list of column names
    """
    signatures = {}
    for col in X_df.columns:
        sig = tuple(np.where(X_df[col].isna().to_numpy())[0])  # which rows are NaN
        signatures.setdefault(sig, []).append(col)

    stages, misc, idx = {}, [], 0
    for cols in signatures.values():
        if len(cols) >= min_stage_size:
            stages[f"stage_{idx:02d}"] = cols
            idx += 1
        else:
            misc.extend(cols)
    if misc:
        stages["stage_misc"] = misc
    return stages


def build_stage_features(X_df: pd.DataFrame, stages: dict) -> pd.DataFrame:
    """For each stage, summarise its sensors per run into mean/std/min/max/range."""
    out = {}
    for name, cols in stages.items():
        block = X_df[cols]
        out[f"{name}_mean"] = block.mean(axis=1)
        out[f"{name}_std"] = block.std(axis=1)
        out[f"{name}_min"] = block.min(axis=1)
        out[f"{name}_max"] = block.max(axis=1)
        out[f"{name}_range"] = block.max(axis=1) - block.min(axis=1)
    feats = pd.DataFrame(out)
    # any all-NaN stage stat -> fill with column median (stable, simple)
    return feats.fillna(feats.median(numeric_only=True))


def load_secom_domain(csv_path: str, min_stage_size: int = 3):
    """Convenience: raw CSV -> (X_domain, y, feature_names, stages)."""
    df = pd.read_csv(csv_path)
    y = (df["Pass/Fail"].to_numpy() == 1).astype(int)
    X_df = _feature_frame(df)
    stages = assign_stages(X_df, min_stage_size=min_stage_size)
    feats = build_stage_features(X_df, stages)
    return feats.to_numpy(), y, list(feats.columns), stages


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data/uci-secom.csv"
    X, y, names, stages = load_secom_domain(path)
    print(f"discovered {len(stages)} process stages from missing-value patterns")
    print(f"domain feature matrix: {X.shape}  (vs 590 raw signals)")
    sizes = sorted((len(c) for c in stages.values()), reverse=True)
    print(f"largest stages (sensor counts): {sizes[:8]}")