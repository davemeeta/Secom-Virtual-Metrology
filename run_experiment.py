"""
End-to-end runner: fully-supervised baseline + label-efficiency curve.

Run from the project root:
    python run_experiment.py
Outputs:
    outputs/label_efficiency.png   <- the headline chart
    outputs/results.txt            <- numbers
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_loader import load_secom
from baseline import evaluate_cv
from semisupervised import run_label_efficiency

DATA = os.environ.get("SECOM_CSV", "data/uci-secom.csv")
OUT = "outputs"


def plot_curve(summary, path):
    fracs = sorted(summary.keys())
    sup_m = [summary[f]["supervised"][0] for f in fracs]
    sup_s = [summary[f]["supervised"][1] for f in fracs]
    semi_m = [summary[f]["semi"][0] for f in fracs]
    semi_s = [summary[f]["semi"][1] for f in fracs]
    xs = [f * 100 for f in fracs]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(xs, sup_m, yerr=sup_s, marker="o", capsize=3,
                label="Supervised (labelled data only)")
    ax.errorbar(xs, semi_m, yerr=semi_s, marker="s", capsize=3,
                label="Semi-supervised (+ unlabelled data)")
    ax.set_xlabel("Labelled fraction of training data (%)")
    ax.set_ylabel("PR-AUC on held-out test set")
    ax.set_title("SECOM yield prediction: label efficiency")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"saved {path}")


def main():
    os.makedirs(OUT, exist_ok=True)
    X, y, names = load_secom(DATA)
    lines = [f"Dataset: X={X.shape}, failures={int(y.sum())}, "
             f"imbalance={(y==0).sum()/max(y.sum(),1):.1f}:1\n"]

    print("[1/2] fully-supervised baseline ...")
    base = evaluate_cv(X, y)
    lines.append(f"Baseline (5-fold CV): PR-AUC={base['pr_auc']:.3f}, "
                 f"ROC-AUC={base['roc_auc']:.3f}, "
                 f"recall(fail)={base['recall_fail']:.3f}\n")

    print("[2/2] label-efficiency experiment ...")
    summary = run_label_efficiency(X, y, n_seeds=10)
    lines.append("\nLabel efficiency (PR-AUC, mean ± std over seeds):\n")
    lines.append("frac   supervised        semi-supervised\n")
    for f in sorted(summary):
        s_m, s_s = summary[f]["supervised"]
        z_m, z_s = summary[f]["semi"]
        lines.append(f"{f:>4.0%}  {s_m:.3f} ± {s_s:.3f}   {z_m:.3f} ± {z_s:.3f}\n")

    plot_curve(summary, os.path.join(OUT, "label_efficiency.png"))
    with open(os.path.join(OUT, "results.txt"), "w") as fh:
        fh.writelines(lines)
    print("".join(lines))


if __name__ == "__main__":
    main()
