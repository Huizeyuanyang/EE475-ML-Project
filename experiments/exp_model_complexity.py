"""Model complexity: training vs validation accuracy as a nonlinear model gets more flexible.

Owner: B (added to the original plan). Course: model complexity, under- and overfitting (11.2-11.3),
kernels 12, trees 14.

Design
    Features: KeyNormalizer("median") -> HandDesignedFeatures -> StandardScaler (A),
    fit on the training years only.
    Two complexity knobs, each swept while everything else stays fixed:
        RBF kernel SVM, gamma (kernel width): small gamma = wide, smooth kernel (simple model);
            large gamma = narrow kernel that can memorize every training point.
        Random forest, max_depth: shallow trees = simple model; unlimited depth = complex.
    For each setting: top-1 on the training years and on the validation year.
    The book's picture: training accuracy keeps rising with complexity, validation accuracy
    rises then falls, and the best setting is at the validation peak.

Output
    results/exp_model_complexity_val.csv  (model, knob, value, train_top1, val_top1, val_mrr)
    results/exp_model_complexity_val.png  one panel per model, training and validation top-1

Run
    python -m experiments.exp_model_complexity
    (validation year only: this experiment chooses settings, so it never touches the test years)
"""
import numpy as np

from qbsh import config
from qbsh.data import load_queries, year_split
from qbsh.evaluation import save_results, score_report
from qbsh.features import HandDesignedFeatures, KeyNormalizer, StandardScaler
from qbsh.kernel_tree import KernelSVM, RandomForest

from .common import parse_args

# Histograms off until C's histograms.py is implemented (as in the other B experiments).
USE_HISTOGRAMS = False

SWEEPS = {
    # model label: (knob name, values, model factory)
    "RBF kernel SVM": ("gamma", [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0],
                       lambda v: KernelSVM(C=10.0, gamma=v)),
    "random forest": ("max_depth", [1, 2, 3, 4, 6, 8, 12, 16, 24, 32],
                      lambda v: RandomForest(n_trees=300, max_depth=v)),
}


def features(train, val):
    X_tr, X_va = train.pitch, val.pitch
    for step in [KeyNormalizer("median"),
                 HandDesignedFeatures(use_pitch_hist=USE_HISTOGRAMS, use_interval_hist=USE_HISTOGRAMS),
                 StandardScaler()]:
        step.fit(X_tr, train.song_id)
        X_tr, X_va = step.transform(X_tr), step.transform(X_va)
    return X_tr, X_va


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(SWEEPS), figsize=(5.5 * len(SWEEPS), 4))
    for ax, (model, (knob, values, _)) in zip(axes, SWEEPS.items()):
        pts = [r for r in rows if r["model"] == model]
        x = [r["value"] for r in pts]
        ax.plot(x, [r["train_top1"] for r in pts], marker="o", label="training years")
        ax.plot(x, [r["val_top1"] for r in pts], marker="o", label="validation year")
        best = max(pts, key=lambda r: r["val_top1"])
        ax.axvline(best["value"], color="gray", ls=":", lw=1,
                   label=f"best {knob} = {best['value']:g} (val {best['val_top1']:.3f})")
        ax.set_xscale("log")
        ax.set_ylim(0, 1.02)
        ax.set_xlabel(f"{knob}  (more complex ->)")
        ax.set_ylabel("top-1 accuracy")
        ax.set_title(model)
        ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def main():
    parse_args(__doc__)      # accepts --help; there is no --final (see Run above)
    train, val, _ = year_split(load_queries())
    X_tr, X_va = features(train, val)
    print(f"train {len(train)} | val {len(val)} | {X_tr.shape[1]} features")
    rows = []
    for model, (knob, values, make) in SWEEPS.items():
        for v in values:
            m = make(v).fit(X_tr, train.song_id)
            va = score_report(m.predict_scores(X_va), val.song_id)
            row = {"model": model, "knob": knob, "value": v,
                   "train_top1": score_report(m.predict_scores(X_tr), train.song_id)["top1"],
                   "val_top1": va["top1"], "val_mrr": va["mrr"]}
            print(f"  {model:15s} {knob}={v:<7g} train top1={row['train_top1']:.3f}  "
                  f"val top1={row['val_top1']:.3f}")
            rows.append(row)
    print(save_results(rows, "exp_model_complexity_val"))
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(plot(rows, config.RESULTS_DIR / "exp_model_complexity_val.png"))


if __name__ == "__main__":
    main()
