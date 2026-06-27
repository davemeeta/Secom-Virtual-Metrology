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
4. **Process-stage domain features** (`src/domain_features.py`) — group the 590
   anonymised signals into process stages by their *missing-value signature*
   (sensors from the same step go missing as a block), then summarise each stage
   per run (mean / std / min / max / range). `src/compare_features.py` tests raw
   vs. domain features head-to-head.

## The headline result

PR-AUC vs. labelled fraction, supervised vs. semi-supervised. The gap between
the two curves is the value of the unlabelled process data. Error bars are
mean ± std across random seeds (set `n_seeds` in `run_experiment.py`).

![Label-efficiency curve: PR-AUC vs. labelled fraction, supervised vs. semi-supervised](outputs/label_efficiency.png)

**Fully-supervised baseline** (5-fold CV, all labels): PR-AUC **0.188**,
ROC-AUC 0.728, failure-class recall 0.048.

**Label efficiency** (PR-AUC, mean ± std):

| Labelled fraction | Supervised | Semi-supervised |
|---|---|---|
| 5%  | 0.115 ± 0.059 | 0.094 ± 0.036 |
| 10% | 0.104 ± 0.031 | 0.097 ± 0.021 |
| 20% | 0.108 ± 0.029 | **0.130 ± 0.044** |
| 40% | 0.137 ± 0.041 | 0.132 ± 0.036 |
| 80% | 0.175 ± 0.048 | **0.195 ± 0.055** |

Self-training adds a clear lift at the 20% and 80% label budgets and is roughly
even elsewhere — a real but inconsistent gain, which is exactly what makes
SECOM a worthwhile semi-supervised problem rather than a solved one.

> Note: SECOM is a deliberately hard, weak-signal dataset, so the gains are
> modest and the error bars overlap — the honest starting point, not the end.
> Improving it (consistency-regularised SSL, process-stage domain features,
> better pseudo-label thresholds, more seeds) is the research direction.

## Run it

```bash
pip install -r requirements.txt
python run_experiment.py          # baseline + label-efficiency curve -> outputs/
python src/compare_features.py    # raw vs. process-stage domain features
streamlit run app.py              # interactive dashboard
```

## Process-stage domain features

Grouping the 590 signals by missing-value signature yields **36 process stages**,
compressed into **180 stage-summary features**. Head-to-head against the 474
cleaned raw signals (5-fold CV, same model):

| Feature set | # features | PR-AUC | ROC-AUC |
|---|---|---|---|
| Raw signals | 474 | 0.188 | 0.728 |
| Process-stage domain | 180 | 0.155 | 0.728 |

The domain features match ROC-AUC with **62% fewer, interpretable features**, at
a small PR-AUC cost — domain structure buys compactness and interpretability
here rather than raw accuracy. The natural next step is combining raw + domain
features, or smarter per-stage aggregation.

## Dashboard

`streamlit run app.py` opens a self-service view: switch between raw and domain
features, set the labelled-data budget, and see supervised vs. semi-supervised
PR-AUC, precision–recall curves, and the signals most informative about yield
(by mutual information) — the variables a model-based controller would watch.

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
│   ├── data_loader.py          # load + preprocess (raw)
│   ├── baseline.py             # supervised reference
│   ├── semisupervised.py       # label-efficiency experiment
│   ├── domain_features.py      # process-stage domain features
│   ├── compare_features.py     # raw vs. domain comparison
│   └── experiment_api.py       # logic backing the dashboard
├── app.py                      # Streamlit dashboard
├── run_experiment.py           # end-to-end runner -> outputs/
├── outputs/                    # chart + metrics (generated)
└── requirements.txt
```

---

**Developed by Meeta Dave** — M.Eng. Web Engineering, TU Chemnitz
Portfolio: [davemeeta.github.io](https://davemeeta.github.io) · LinkedIn: [linkedin.com/in/meetadave](https://linkedin.com/in/meetadave)
