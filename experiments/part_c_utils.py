"""Helpers for C's experiment scripts (exp_dimred, analyze_confusion, exp_main_grid).  Owner: C

* default_classifier(): B's SoftmaxRegression once it works, NearestCentroid until then,
  so the scripts run today and switch over automatically when B merges.
* MLPEmbedding: D's MLPClassifier.embed() wrapped as a Transformer (representation R6).
* Plot helpers: figures go to results/figures/<name>_{val,test}.png.
"""
from __future__ import annotations

import numpy as np

from qbsh import config
from qbsh.baselines import NearestCentroid
from qbsh.contracts import Transformer
from qbsh.features import HandDesignedFeatures, KeyNormalizer, StandardScaler, impute_unvoiced
from qbsh.pipeline import FunctionStep

FIG_DIR = config.RESULTS_DIR / "figures"


# ---------------------------------------------------------------- feature steps (shared defaults)

def contour_steps():
    """R2: key-normalized contour (median), unvoiced frames imputed, standardized. 250-d."""
    return [KeyNormalizer("median"), FunctionStep(impute_unvoiced), StandardScaler()]


def hand_steps(**kwargs):
    """R4 (default) or R3 (histograms off): HandDesignedFeatures after key normalization."""
    return [KeyNormalizer("median"), HandDesignedFeatures(**kwargs), StandardScaler()]


def fit_transform_steps(steps, X_train, y_train, *others):
    """Fit `steps` on the training rows; return the transformed training rows and others."""
    Z = X_train
    for s in steps:
        Z = s.fit(Z, y_train).transform(Z)
    out = [Z]
    for X in others:
        for s in steps:
            X = s.transform(X)
        out.append(X)
    return out


# ---------------------------------------------------------------- classifier with fallback

def _works(make_model) -> bool:
    X = np.random.default_rng(0).normal(size=(12, 3))
    y = np.arange(12) % 3
    try:
        make_model().fit(X, y).predict_scores(X)
        return True
    except NotImplementedError:
        return False


def default_classifier():
    """-> (name, factory). SoftmaxRegression when B's code runs, else NearestCentroid."""
    from qbsh.linear import SoftmaxRegression
    if _works(SoftmaxRegression):
        return "softmax", SoftmaxRegression
    print("  note  SoftmaxRegression not implemented yet -> using NearestCentroid as the classifier")
    return "nearest_centroid", NearestCentroid


class MLPEmbedding(Transformer):
    """R6: fit D's MLPClassifier on (X, y) and output its last hidden layer (learned features)."""

    def __init__(self, **mlp_kwargs):
        self.mlp_kwargs = {"hidden": (256, 128), **mlp_kwargs}

    def fit(self, X, y=None):
        from qbsh.nonlinear import MLPClassifier
        if y is None:
            raise ValueError("MLPEmbedding needs labels to train the network")
        self.mlp_ = MLPClassifier(**self.mlp_kwargs).fit(X, y)
        return self

    def transform(self, X):
        return self.mlp_.embed(X)


# ---------------------------------------------------------------- plotting

def plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as pyplot
    return pyplot


def save_fig(fig, name: str, final: bool) -> str:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{name}_{'test' if final else 'val'}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt().close(fig)
    print(f"  figure {path}")
    return str(path)
