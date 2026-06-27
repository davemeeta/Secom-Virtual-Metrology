"""
Supervised baseline: the reference point the semi-supervised method must beat.

We train a gradient-boosted tree classifier on the FULL labelled data and report
metrics that are meaningful under heavy imbalance. Accuracy is deliberately NOT
the headline: a model predicting "pass" for everything scores ~93% accuracy here
while catching zero failures. PR-AUC (average precision) and recall on the
failure class are what matter.
"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import average_precision_score, recall_score, roc_auc_score


def make_model(random_state: int = 0) -> HistGradientBoostingClassifier:
    """Base estimator used everywhere (handles NaN natively; supports class weights)."""
    return HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.06,
        max_depth=None,
        l2_regularization=1.0,
        class_weight="balanced",  # counteract the 14:1 imbalance
        random_state=random_state,
    )


def evaluate_cv(X, y, n_splits: int = 5, random_state: int = 0) -> dict:
    """Stratified cross-validated metrics for the fully-supervised baseline."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    model = make_model(random_state)

    proba = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
    preds = (proba >= 0.5).astype(int)

    return {
        "pr_auc": average_precision_score(y, proba),
        "roc_auc": roc_auc_score(y, proba),
        "recall_fail": recall_score(y, preds, pos_label=1, zero_division=0),
        "n_fail": int(y.sum()),
    }


if __name__ == "__main__":
    import sys
    from data_loader import load_secom

    path = sys.argv[1] if len(sys.argv) > 1 else "data/uci-secom.csv"
    X, y, _ = load_secom(path)
    m = evaluate_cv(X, y)
    print("Fully-supervised baseline (5-fold CV):")
    print(f"  PR-AUC      : {m['pr_auc']:.3f}")
    print(f"  ROC-AUC     : {m['roc_auc']:.3f}")
    print(f"  Recall(fail): {m['recall_fail']:.3f}  over {m['n_fail']} failures")