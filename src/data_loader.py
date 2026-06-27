"""
SECOM data loading and preprocessing.

The SECOM dataset (UCI Machine Learning Repository) contains 1,567 wafer runs
from a real semiconductor manufacturing process, each described by 590 in-line
sensor signals plus a pass/fail yield label. Only ~104 runs are failures
(a ~14:1 imbalance), there are ~42k missing values, and many columns are
near-constant noise. This is the core "limited reference data" challenge.

Label convention used downstream:
    0  = pass  (original -1)
    1  = fail  (original  1)   <- the rare, interesting class
"""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold


def load_raw(csv_path: str) -> pd.DataFrame:
    """Load the combined uci-secom.csv (Time + 590 features + Pass/Fail)."""
    return pd.read_csv(csv_path)


def preprocess(df: pd.DataFrame, variance_threshold: float = 0.0):
    """
    Turn the raw frame into a model-ready (X, y).

    Steps:
      1. Drop the Time column (not a process signal).
      2. Map labels  -1 -> 0 (pass),  1 -> 1 (fail).
      3. Drop constant / near-constant feature columns (pure noise).
      4. Median-impute the remaining missing sensor readings.

    Returns
    -------
    X : np.ndarray  (n_samples, n_features)
    y : np.ndarray  (n_samples,)  in {0, 1}
    feature_names : list[str]
    """
    df = df.copy()

    # 1. label column is the last one ("Pass/Fail")
    y_raw = df["Pass/Fail"].to_numpy()
    y = (y_raw == 1).astype(int)  # fail -> 1, pass -> 0

    # 2. features = everything except Time and the label
    X_df = df.drop(columns=["Time", "Pass/Fail"], errors="ignore")
    X_df = X_df.apply(pd.to_numeric, errors="coerce")

    # 3. drop constant / near-constant columns BEFORE imputing,
    #    using a non-NaN copy just to measure variance
    var_mask_input = X_df.fillna(X_df.median(numeric_only=True))
    selector = VarianceThreshold(threshold=variance_threshold)
    selector.fit(var_mask_input.to_numpy())
    keep = selector.get_support()
    X_df = X_df.loc[:, keep]
    feature_names = list(X_df.columns)

    # 4. median imputation for the remaining missing values
    imputer = SimpleImputer(strategy="median")
    X = imputer.fit_transform(X_df.to_numpy())

    return X, y, feature_names


def load_secom(csv_path: str):
    """Convenience: raw load + preprocess in one call."""
    return preprocess(load_raw(csv_path))


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data/uci-secom.csv"
    X, y, names = load_secom(path)
    print(f"X shape: {X.shape}  (after dropping constant columns)")
    print(f"y shape: {y.shape}")
    print(f"failures (y=1): {int(y.sum())}  |  passes (y=0): {int((y == 0).sum())}")
    print(f"imbalance ratio: {(y == 0).sum() / max(y.sum(), 1):.1f} : 1")
