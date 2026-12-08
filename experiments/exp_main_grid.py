"""Main comparison: feature representations x matching strategies.          Owner: C

Question (experiment plan v2, Sec. 5.1)
    Do the learned models beat the similarity baseline, and on which features?

Design
    Rows (representations), all built from the raw pitch matrix and fit on the training years only:
        R1 raw       raw pitch, no key normalization, unvoiced = 0                    250-d
        R2 contour   key-normalized (median), imputed, standardized contour          250-d
        R3 stats     contour statistics + degree-2 polynomial features, standardized
        R4 hand      R3 + pitch and interval histograms (the default HandDesignedFeatures)
        R5 pca       PCA of R2 (n_components: --pca, default 10 = one-SE choice from exp_dimred)
        R6 embed     last hidden layer of D's MLP trained on R2 (needs nonlinear.MLPClassifier)
    Columns (matching strategies):
        nearest_centroid, nearest_query (similarity baseline), softmax (B), mlp (D)
    R6 x mlp is the same model as R2 x mlp, so it is not run twice.
    Every cell reports top-1/5/10 and MRR with a 95% bootstrap confidence interval over the
    scored queries. Cells whose code is still a stub print "skip" and are filled in by rerunning.

Output
    results/exp_main_grid_{val,test}.csv       one row per cell
    results/figures/main_grid_top1_*.png        top-1 heatmap

Run
    python -m experiments.exp_main_grid [--final] [--pca N]
"""
import argparse

import numpy as np

from qbsh.baselines import NearestCentroid, NearestQuery, RawPitch
from qbsh.evaluation import bootstrap_ci, save_results, score_report
from qbsh.linear import SoftmaxRegression
from qbsh.nonlinear import MLPClassifier
from qbsh.pipeline import Pipeline
from qbsh.reduction import PCA

from .common import load_split, results_name, run_or_skip
from .part_c_utils import MLPEmbedding, contour_steps, hand_steps, plt, save_fig


def representations(n_pca: int):
    return {
        "R1 raw": lambda: [RawPitch()],
        "R2 contour": contour_steps,
        "R3 stats": lambda: hand_steps(use_pitch_hist=False, use_interval_hist=False),
        "R4 hand": hand_steps,
        "R5 pca": lambda: contour_steps() + [PCA(n_pca)],
        "R6 embed": lambda: contour_steps() + [MLPEmbedding()],
    }


MODELS = {
    "nearest_centroid": NearestCentroid,
    "nearest_query": NearestQuery,
    "softmax": SoftmaxRegression,
    "mlp": MLPClassifier,
}


def run_cell(rep, model_name, make_steps, train, target):
    model = Pipeline(make_steps(), MODELS[model_name]())
    scores = model.fit(train.pitch, train.song_id).predict_scores(target.pitch)
    dim = model.transform(train.pitch[:2]).shape[1]
    return {"representation": rep, "model": model_name, "dim": dim,
            **score_report(scores, target.song_id), **bootstrap_ci(scores, target.song_id)}


def plot_grid(rows, reps, final):
    table = np.full((len(reps), len(MODELS)), np.nan)
    for r in rows:
        table[reps.index(r["representation"]), list(MODELS).index(r["model"])] = r["top1"]
    p = plt()
    fig, ax = p.subplots(figsize=(6.4, 4.4))
    im = ax.imshow(table, cmap="viridis", vmin=0, vmax=max(np.nanmax(table), 0.05))
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            if np.isnan(table[i, j]):
                same = reps[i] == "R6 embed" and list(MODELS)[j] == "mlp"
                ax.text(j, i, "= R2×mlp" if same else "not run", ha="center", va="center",
                        fontsize=7, color="0.45")
                continue
            ax.text(j, i, f"{table[i, j]:.3f}", ha="center", va="center", fontsize=8,
                    color="white" if table[i, j] < 0.6 * np.nanmax(table) else "black")
    ax.set(xticks=range(len(MODELS)), xticklabels=[m.replace("_", "\n") for m in MODELS],
           yticks=range(len(reps)), yticklabels=reps,
           title=f"Top-1 accuracy ({'test years 2008-09' if final else 'validation year 2007'})")
    ax.tick_params(axis="x", labelsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)
    save_fig(fig, "main_grid_top1", final)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--final", action="store_true", help="score on the TEST years (once, at the end)")
    parser.add_argument("--pca", type=int, default=10,
                        help="PCA components for R5 (default 10: one-SE choice for R2 in exp_dimred)")
    args = parser.parse_args()
    train, target = load_split(args.final)
    reps = representations(args.pca)
    rows = []
    for rep, make_steps in reps.items():
        for model_name in MODELS:
            if rep == "R6 embed" and model_name == "mlp":
                continue                                   # identical to R2 contour x mlp
            rows += run_or_skip(f"{rep} x {model_name}",
                                lambda: run_cell(rep, model_name, make_steps, train, target))
    if rows:
        print(save_results(rows, results_name("exp_main_grid", args.final)))
        plot_grid(rows, list(reps), args.final)
        print("\ntop-1 [95% CI]")
        for r in rows:
            print(f"  {r['representation']:<11} {r['model']:<17} {r['top1']:.3f} "
                  f"[{r['top1_lo']:.3f}, {r['top1_hi']:.3f}]   MRR {r['mrr']:.3f}")


if __name__ == "__main__":
    main()
