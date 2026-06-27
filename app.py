"""
SECOM virtual-metrology dashboard.

A small self-service view over the project: pick a feature set and a labelled-
data budget, and see how supervised vs. semi-supervised yield prediction holds
up — plus which process signals carry the most information about failures.

Run from the project root:
    pip install -r requirements.txt
    streamlit run app.py
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
CSV = os.path.join(HERE, "data", "uci-secom.csv")

from experiment_api import get_features, evaluate_split, top_signals  # noqa: E402

st.set_page_config(page_title="SECOM Virtual Metrology", layout="wide")


@st.cache_data(show_spinner=False)
def cached_features(feature_set):
    X, y, names, info = get_features(CSV, feature_set)
    return X, y, names, info


@st.cache_data(show_spinner=True)
def cached_eval(feature_set, frac, seed):
    X, y, names, _ = get_features(CSV, feature_set)
    return evaluate_split(X, y, frac=frac, seed=seed)


@st.cache_data(show_spinner=True)
def cached_top_signals(feature_set, k, seed):
    X, y, names, _ = get_features(CSV, feature_set)
    return top_signals(X, y, names, k=k, seed=seed)


# ---------------- sidebar ----------------
st.sidebar.title("Controls")
feature_set = st.sidebar.radio(
    "Feature set",
    ["raw", "domain"],
    format_func=lambda s: "Raw sensor signals" if s == "raw"
    else "Process-stage domain features",
)
frac = st.sidebar.slider("Labelled fraction of training data", 0.05, 0.80, 0.20, 0.05)
seed = st.sidebar.number_input("Random seed", min_value=0, max_value=999, value=0, step=1)

# ---------------- header ----------------
st.title("SECOM — Semi-Supervised Virtual Metrology")
st.caption(
    "Predicting semiconductor wafer yield from in-line sensor signals, and "
    "studying how few labelled runs are needed. Built on the UCI SECOM dataset."
)

X, y, names, info = cached_features(feature_set)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Wafer runs", f"{len(y):,}")
c2.metric("Features", f"{X.shape[1]:,}")
c3.metric("Failures", f"{int(y.sum())}")
c4.metric("Imbalance", f"{(y == 0).sum() / max(y.sum(), 1):.0f} : 1")
c5.metric("Process stages", info["n_stages"])

st.divider()

# ---------------- model comparison ----------------
left, right = st.columns([1, 1])

with left:
    st.subheader("Supervised vs. semi-supervised")
    res = cached_eval(feature_set, float(frac), int(seed))
    delta = res["semi_pr_auc"] - res["sup_pr_auc"]
    m1, m2 = st.columns(2)
    m1.metric("Supervised PR-AUC", f"{res['sup_pr_auc']:.3f}")
    m2.metric("Semi-supervised PR-AUC", f"{res['semi_pr_auc']:.3f}",
              delta=f"{delta:+.3f}")
    st.caption(
        f"At {frac:.0%} labels: {res['n_labelled']} labelled runs "
        f"({res['n_labelled_fail']} of them failures). "
        "Higher PR-AUC is better; the rare failure class is what matters."
    )

with right:
    st.subheader("Precision–recall on held-out test set")
    fig, ax = plt.subplots(figsize=(5, 3.6))
    rec_s, prec_s = res["pr_curve"]["supervised"]
    rec_z, prec_z = res["pr_curve"]["semi"]
    ax.plot(rec_s, prec_s, label="Supervised")
    ax.plot(rec_z, prec_z, label="Semi-supervised")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig)

st.divider()

# ---------------- top signals ----------------
st.subheader("Signals most informative about yield")
st.caption(
    "Ranked by mutual information with the pass/fail label — the variables a "
    "model-based controller would prioritise watching."
)
top = cached_top_signals(feature_set, 12, int(seed))
top_df = pd.DataFrame(top, columns=["signal", "mutual_information"]).set_index("signal")
st.bar_chart(top_df)

st.divider()
st.caption(
    "Developed by Meeta Dave — M.Eng. Web Engineering, TU Chemnitz"
    )
st.markdown(
    '<a href="https://davemeeta.github.io" target="_blank" '
    'style="display:inline-block;padding:0.5rem 1.1rem;background:#3A5589;'
    'color:#fff;border-radius:0.5rem;text-decoration:none;font-weight:600;">'
    'View my portfolio</a>',
    unsafe_allow_html=True,
)