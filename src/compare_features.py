"""
Does process-stage domain structure help?

Compares the fully-supervised baseline on:
  - RAW    : the 474 cleaned raw sensor signals
  - DOMAIN : the compact process-stage summary features

Same model, same CV, same metric (PR-AUC). This is the experiment that
justifies the "enrich process data with domain knowledge" claim instead of
just asserting it.
"""

import sys

from data_loader import load_secom
from domain_features import load_secom_domain
from baseline import evaluate_cv


def main(path):
    print("RAW features ...")
    Xr, yr, _ = load_secom(path)
    raw = evaluate_cv(Xr, yr)

    print("DOMAIN (process-stage) features ...")
    Xd, yd, names, stages = load_secom_domain(path)
    dom = evaluate_cv(Xd, yd)

    print("\n              n_features   PR-AUC   ROC-AUC   recall(fail)")
    print(f"  raw         {Xr.shape[1]:>6}     {raw['pr_auc']:.3f}    "
          f"{raw['roc_auc']:.3f}     {raw['recall_fail']:.3f}")
    print(f"  domain      {Xd.shape[1]:>6}     {dom['pr_auc']:.3f}    "
          f"{dom['roc_auc']:.3f}     {dom['recall_fail']:.3f}")
    print(f"\n  {len(stages)} process stages discovered from missing-value patterns")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/uci-secom.csv")