"""
The core experiment: label efficiency under scarce reference data.

This is the part that maps directly onto the Fraunhofer ENAS brief
("accurate predictions with limited reference data", "semi-supervised
approaches to incorporate unlabeled data") and the part that most public
SECOM notebooks skip.

Procedure
---------
1. Hold out a fixed, fully-labelled TEST set (stratified).
2. From the training pool, reveal only a fraction `f` of the labels.
   The rest are marked unlabelled (-1) but still fed to the model.
3. Compare two models at each `f`:
     - SUPERVISED      : trained on the labelled subset only.
     - SEMI-SUPERVISED : SelfTrainingClassifier that also uses the
                         unlabelled rows via iterative pseudo-labelling.
4. Evaluate both on the held-out test set (PR-AUC).
5. Repeat over several seeds and average.

The headline result is the curve of PR-AUC vs. labelled fraction: the gap
between the two lines is the value of using unlabelled process data.
"""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.metrics import average_precision_score

from baseline import make_model


def _mask_labels(y_train, frac, rng):
    """Return a label vector where (1-frac) of entries are -1 (unlabelled),
    stratified so the revealed subset keeps some failures."""
    idx = np.arange(len(y_train))
    labelled_idx, _ = train_test_split(
        idx, train_size=frac, stratify=y_train, random_state=rng
    )
    y_masked = np.full_like(y_train, fill_value=-1)
    y_masked[labelled_idx] = y_train[labelled_idx]
    return y_masked, labelled_idx


def run_label_efficiency(
    X,
    y,
    fractions=(0.05, 0.10, 0.20, 0.40, 0.80),
    n_seeds: int = 5,
    test_size: float = 0.30,
):
    """Returns dict: fraction -> {supervised: (mean, std), semi: (mean, std)}."""
    results = {f: {"supervised": [], "semi": []} for f in fractions}

    for seed in range(n_seeds):
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=seed
        )

        for f in fractions:
            y_masked, labelled_idx = _mask_labels(y_tr, f, seed)

            # --- supervised on labelled subset only ---
            sup = make_model(seed)
            sup.fit(X_tr[labelled_idx], y_tr[labelled_idx])
            p_sup = sup.predict_proba(X_te)[:, 1]
            results[f]["supervised"].append(average_precision_score(y_te, p_sup))

            # --- semi-supervised: also exploits the unlabelled rows ---
            semi = SelfTrainingClassifier(make_model(seed), threshold=0.85, max_iter=5)
            semi.fit(X_tr, y_masked)
            p_semi = semi.predict_proba(X_te)[:, 1]
            results[f]["semi"].append(average_precision_score(y_te, p_semi))

    summary = {}
    for f in fractions:
        summary[f] = {
            "supervised": (float(np.mean(results[f]["supervised"])),
                           float(np.std(results[f]["supervised"]))),
            "semi": (float(np.mean(results[f]["semi"])),
                     float(np.std(results[f]["semi"]))),
        }
    return summary


if __name__ == "__main__":
    import sys
    from data_loader import load_secom

    path = sys.argv[1] if len(sys.argv) > 1 else "data/uci-secom.csv"
    X, y, _ = load_secom(path)
    summ = run_label_efficiency(X, y, n_seeds=3)
    print("frac  supervised(PR-AUC)   semi-supervised(PR-AUC)")
    for f, r in summ.items():
        s_m, s_s = r["supervised"]
        z_m, z_s = r["semi"]
        print(f"{f:>4.0%}   {s_m:.3f} ± {s_s:.3f}        {z_m:.3f} ± {z_s:.3f}")