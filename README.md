# Semi-Supervised Virtual Metrology for Semiconductor Yield Prediction

A data-driven surrogate model for a semiconductor manufacturing process,
built to study **accurate yield prediction under limited reference data** —
the central challenge in data-based methods for semiconductor process control.

This project is a lightweight *virtual metrology* layer of the kind that sits
inside a process digital twin: it predicts the pass/fail yield of a wafer run
directly from in-line sensor signals, and asks how few labelled runs are
actually needed to do so.

## Why this problem

In real fabs, labelled outcomes (metrology / end-of-line test results) are
scarce and expensive, while raw sensor data is abundant and mostly unlabelled.
The interesting question is therefore not "can we classify with all the labels"
but **"how well can we predict when most data is unlabelled?"** — which is where
semi-supervised learning earns its place.

## Dataset

[SECOM](https://archive.ics.uci.edu/dataset/179/secom) (UCI Machine Learning
Repository): real data from a modern semiconductor process.

- 1,567 wafer runs, 590 in-line sensor signals, pass/fail yield label
- Only ~104 failures → ~14:1 class imbalance (the rare class is what matters)
- ~42k missing values and many near-constant noise columns

`data/uci-secom.csv` is the combined Time + features + `Pass/Fail` table.

## Approach

1. **Preprocess** (`src/data_loader.py`) — drop the timestamp, map labels
   (pass → 0, fail → 1), drop constant/near-constant columns, median-impute.
2. **Supervised baseline** (`src/baseline.py`) — gradient-boosted trees with
   balanced class weights; evaluated with **PR-AUC** and failure-class recall,
   not accuracy (accuracy is meaningless at 14:1).
3. **Label-efficiency experiment** (`src/semisupervised.py`) — the core. Reveal
   only *f* % of training labels, hide the rest, and compare a supervised model
   (labelled data only) against a self-training model that also exploits the
   unlabelled runs. Sweep *f* and average over seeds.

## The headline result

`outputs/label_efficiency.png` — PR-AUC vs. labelled fraction, supervised vs.
semi-supervised. The gap between the two curves is the value of the unlabelled
process data.

> Note: SECOM is a deliberately hard, weak-signal dataset. With a plain
> self-training baseline the semi-supervised gain is real but inconsistent
> across label budgets — which is the honest starting point, not the end.
> Improving it (consistency-regularised SSL, process-stage domain features,
> better pseudo-label thresholds, more seeds) is exactly the research direction.

## Run it

```bash
pip install -r requirements.txt
python run_experiment.py          # baseline + label-efficiency curve -> outputs/
```

## Next steps / extensions

- **Domain-knowledge features:** group the 590 signals into process stages
  (SECOM features cluster by missing-value pattern) and compare against raw input.
- **Stronger SSL:** label propagation / spreading, co-training, or a
  consistency-regularised neural model.
- **Process-optimisation nod:** use SHAP / feature importance on the surrogate
  to surface which signals most drive predicted failure — the variables a
  model-based controller would watch.
- **Self-service view:** a small Streamlit dashboard over the label-efficiency
  curve and per-run predictions.

## Project layout

```
secom-virtual-metrology/
├── data/uci-secom.csv          # the dataset
├── src/
│   ├── data_loader.py          # load + preprocess
│   ├── baseline.py             # supervised reference
│   └── semisupervised.py       # label-efficiency experiment
├── run_experiment.py           # end-to-end runner -> outputs/
├── outputs/                    # chart + metrics (generated)
└── requirements.txt
```
