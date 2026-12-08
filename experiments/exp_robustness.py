"""Robustness: does the learned model hold up better than the non-learned baseline when the hum gets worse?

Owner: B (added to the original plan). It reuses A's key normalizers and D's noise functions
without changing either member's experiment; A's exp_key_normalization.py and D's
exp_noise.py keep their own per-member analyses.

Design
    Fit each model once on the clean training years, then score validation queries that
    were made worse in one way at a time:
        key shift   every query transposed by 0..6 semitones (as in exp_key_normalization)
        jitter, dropped voiced frames, tempo   D's qbsh.noise, same strengths as exp_noise.py
    Models:
        baseline (no learning)   NearestQuery on the key-normalized contour (README's baseline)
        softmax                  hand-designed features (B)
        svm_rbf, random_forest   hand-designed features (kernel_tree.py)
        softmax, no key norm.    key-shift panel only: what happens without KeyNormalizer
    If D's noise.py is not merged yet, the noise panels are marked "pending".

Output
    results/exp_robustness_{val,test}.csv  (perturbation, level, model, top1, top5, top10, mrr)
    results/exp_robustness_{val,test}.png  top-1 vs strength, one panel per perturbation

Run
    python -m experiments.exp_robustness [--final]
"""
from qbsh import config
from qbsh.baselines import NearestQuery
from qbsh.evaluation import save_results, score_report
from qbsh.features import HandDesignedFeatures, KeyNormalizer, StandardScaler, impute_unvoiced
from qbsh.kernel_tree import KernelSVM, RandomForest
from qbsh.linear import SoftmaxRegression
from qbsh.pipeline import FunctionStep, Pipeline

from .common import load_split, parse_args, results_name
from .exp_noise import LEVELS as NOISE_LEVELS
from .exp_noise import corrupt

SHIFTS = (0, 1, 2, 3, 4, 5, 6)                 # semitones added to the scored queries
USE_HISTOGRAMS = True                          # include C's pitch/interval histograms

BASELINE = "baseline: nearest query (no learning)"


def contour(method="median"):
    return [KeyNormalizer(method), FunctionStep(impute_unvoiced), StandardScaler()]


def hand(method="median"):
    return [KeyNormalizer(method),
            HandDesignedFeatures(use_pitch_hist=USE_HISTOGRAMS, use_interval_hist=USE_HISTOGRAMS),
            StandardScaler()]


MODELS = {
    BASELINE: lambda: Pipeline(contour(), NearestQuery()),
    "softmax": lambda: Pipeline(hand(), SoftmaxRegression(alpha=1.0, max_its=500, lam=1e-4)),
    "svm_rbf": lambda: Pipeline(hand(), KernelSVM(C=10.0)),
    "random_forest": lambda: Pipeline(hand(), RandomForest(n_trees=500)),
}
KEY_ONLY = {"softmax, no key normalization":
            lambda: Pipeline(hand("none"), SoftmaxRegression(alpha=1.0, max_its=500, lam=1e-4))}

PERTURBATIONS = {"key shift (semitones)": SHIFTS,
                 "jitter (std, semitones)": NOISE_LEVELS["jitter"],
                 "dropped voiced frames (fraction)": NOISE_LEVELS["dropout"],
                 "tempo (playback rate)": NOISE_LEVELS["tempo"]}
NOISE_KIND = {"jitter (std, semitones)": "jitter",
              "dropped voiced frames (fraction)": "dropout",
              "tempo (playback rate)": "tempo"}


def perturb(perturbation, pitch, level):
    if perturbation.startswith("key shift"):
        return pitch + level
    return corrupt(NOISE_KIND[perturbation], pitch, level)


def plot(rows, pending, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(PERTURBATIONS), figsize=(4.6 * len(PERTURBATIONS), 4))
    for ax, (pert, levels) in zip(axes, PERTURBATIONS.items()):
        if pert in pending:
            ax.text(0.5, 0.5, "pending:\nD's noise.py not merged yet", ha="center", va="center",
                    transform=ax.transAxes, color="gray")
        models = list(dict.fromkeys(r["model"] for r in rows if r["perturbation"] == pert))
        for m in models:
            pts = [(r["level"], r["top1"]) for r in rows if r["perturbation"] == pert and r["model"] == m]
            style = dict(lw=2.5, color="black") if m == BASELINE else \
                dict(ls="--", color="gray") if "no key" in m else {}
            ax.plot(*zip(*pts), marker="o", label=m, **style)
        ax.set_xticks(levels)
        ax.set_ylim(0, 1)
        ax.set_xlabel(pert)
        ax.set_ylabel("top-1 accuracy")
        ax.set_title(pert.split(" (")[0])
        if models:
            ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def main():
    args = parse_args(__doc__)
    train, target = load_split(args.final)
    rows, pending = [], set()
    for name, make in {**MODELS, **KEY_ONLY}.items():
        model = make().fit(train.pitch, train.song_id)
        for pert, levels in PERTURBATIONS.items():
            if name in KEY_ONLY and not pert.startswith("key shift"):
                continue
            for level in levels:
                try:
                    X = perturb(pert, target.pitch, level)
                except NotImplementedError as e:
                    pending.add(pert)
                    print(f"  pending  {pert:34s} ({e})")
                    break
                row = {"perturbation": pert, "level": level, "model": name,
                       **score_report(model.predict_scores(X), target.song_id)}
                print(f"  done     {pert:34s} level={level:<5g} {name:40s} top1={row['top1']:.3f}")
                rows.append(row)
    name = results_name("exp_robustness", args.final)
    print(save_results(rows, name))
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(plot(rows, pending, config.RESULTS_DIR / f"{name}.png"))


if __name__ == "__main__":
    main()
