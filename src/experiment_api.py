"""
Pure experiment logic behind the dashboard — no Streamlit here, so it can be
imported and tested on its own. app.py wraps these with caching + UI.
"""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import average_precision_score, precision_recall_curve

import pandas as pd

from data_loader import load_secom
from domain_features import load_secom_domain, assign_stages, _feature_frame
from baseline import make_model


def get_features(csv_path: str, feature_set: str = "raw"):
    """feature_set in {'raw','domain'} -> (X, y, names, info).

    The process-stage count is a fixed property of the dataset's missing-value
    structure, so it is reported in both views (not just the domain one)."""
    if feature_set == "domain":
        X, y, names, stages = load_secom_domain(csv_path)
        n_stages = len(stages)
    else:
        X, y, names = load_secom(csv_path)
        n_stages = len(assign_stages(_feature_frame(pd.read_csv(csv_path))))
    return X, y, names, {"n_stages": n_stages}


def evaluate_split(X, y, frac: float, seed: int = 0):
    """Train supervised vs semi-supervised at a given labelled fraction.
    Returns metrics + PR-curve arrays computed on a held-out test set."""
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=seed
    )
    idx = np.arange(len(y_tr))
    lab, _ = train_test_split(idx, train_size=frac, stratify=y_tr, random_state=seed)

    # supervised: labelled subset only
    sup = make_model(seed)
    sup.fit(X_tr[lab], y_tr[lab])
    p_sup = sup.predict_proba(X_te)[:, 1]

    # semi-supervised: also use the unlabelled rows
    y_masked = np.full_like(y_tr, -1)
    y_masked[lab] = y_tr[lab]
    semi = SelfTrainingClassifier(make_model(seed), threshold=0.85, max_iter=4)
    semi.fit(X_tr, y_masked)
    p_semi = semi.predict_proba(X_te)[:, 1]

    prec_s, rec_s, _ = precision_recall_curve(y_te, p_sup)
    prec_z, rec_z, _ = precision_recall_curve(y_te, p_semi)

    return {
        "sup_pr_auc": float(average_precision_score(y_te, p_sup)),
        "semi_pr_auc": float(average_precision_score(y_te, p_semi)),
        "n_labelled": int(len(lab)),
        "n_labelled_fail": int(y_tr[lab].sum()),
        "pr_curve": {
            "supervised": (rec_s.tolist(), prec_s.tolist()),
            "semi": (rec_z.tolist(), prec_z.tolist()),
        },
    }


def top_signals(X, y, names, k: int = 12, seed: int = 0):
    """Rank features by mutual information with the yield label.
    A lightweight 'which signals matter' view — the variables a model-based
    controller would watch."""
    mi = mutual_info_classif(X, y, random_state=seed)
    order = np.argsort(mi)[::-1][:k]
    return [(names[i], float(mi[i])) for i in order]


if __name__ == "__main__":
    import sys, time

    path = sys.argv[1] if len(sys.argv) > 1 else "data/uci-secom.csv"
    for fs in ("domain", "raw"):
        t = time.time()
        X, y, names, info = get_features(path, fs)
        r = evaluate_split(X, y, frac=0.20, seed=0)
        print(f"[{fs}] X={X.shape} sup={r['sup_pr_auc']:.3f} "
              f"semi={r['semi_pr_auc']:.3f} "
              f"(labelled={r['n_labelled']}, fails={r['n_labelled_fail']}) "
              f"{time.time()-t:.1f}s")
    print("top domain signals:", [n for n, _ in top_signals(*get_features(path, 'domain')[:3])][:5])