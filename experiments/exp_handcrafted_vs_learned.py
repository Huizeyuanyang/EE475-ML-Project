"""Experiment D: hand-designed vs learned features.          Owner: D

Question
    Do features a neural network learns from the pitch contour beat A's
    hand-designed histogram/statistics features?

Design
    hand-designed: KeyNormalizer -> HandDesignedFeatures -> StandardScaler -> MLP
    learned:       KeyNormalizer -> impute_unvoiced -> StandardScaler (250-d contour) -> MLP
    learned -> linear: MLP.embed() activations fed to B's SoftmaxRegression
                   (are the learned features linearly separable?)
    Ablations on the learned MLP: batch norm on/off (13.6), early stopping on/off (13.7).
    Pick hyperparameters on the validation year or with C's cross_validate.

Output
    results/exp_handcrafted_vs_learned_{val,test}.csv  (features, model, top1, top10, mrr)
    results/exp_handcrafted_vs_learned_{val,test}.png  bar chart of top-1 per (features, model)
    The learned -> linear setting (MLP embedding + nearest query / softmax) and the PCA view of
    the embedding are in C's exp_main_grid.py (row R6) and exp_dimred.py.

Run
    python -m experiments.exp_handcrafted_vs_learned [--final]
"""
from qbsh import config
from qbsh.evaluation import evaluate, save_results
from qbsh.features import HandDesignedFeatures, KeyNormalizer, StandardScaler, impute_unvoiced
from qbsh.nonlinear import MLPClassifier
from qbsh.pipeline import FunctionStep, Pipeline

from .common import load_split, parse_args, results_name, run_or_skip


def hand_steps():
    return [KeyNormalizer("median"), HandDesignedFeatures(), StandardScaler()]


def contour_steps():
    return [KeyNormalizer("median"), FunctionStep(impute_unvoiced), StandardScaler()]


SETTINGS = [
    # (features, model name, steps factory, model factory)
    ("hand", "mlp", hand_steps, lambda: MLPClassifier()),
    ("learned", "mlp", contour_steps, lambda: MLPClassifier(hidden=(256, 128))),
    ("learned", "mlp_no_batchnorm", contour_steps, lambda: MLPClassifier(hidden=(256, 128), batch_norm=False)),
    ("learned", "mlp_no_early_stop", contour_steps, lambda: MLPClassifier(hidden=(256, 128), early_stopping=False)),
]


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [f"{r['features']}\n{r['model']}" for r in rows]
    top1 = [r["top1"] for r in rows]
    fig, ax = plt.subplots(figsize=(1.8 * len(rows) + 1, 4))
    bars = ax.bar(range(len(rows)), top1, color=["tab:orange" if r["features"] == "hand" else "tab:blue" for r in rows])
    ax.bar_label(bars, fmt="%.3f", fontsize=8)
    ax.set_xticks(range(len(rows)), labels, fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("top-1 accuracy")
    ax.set_title("Hand-designed vs learned features (MLP)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def main():
    args = parse_args(__doc__)
    train, target = load_split(args.final)
    rows = []
    for features, name, make_steps, make_model in SETTINGS:
        rows += run_or_skip(f"{features}/{name}", lambda: {"features": features, "model": name, **evaluate(
            Pipeline(make_steps(), make_model()), train.pitch, train.song_id, target.pitch, target.song_id)})
    if rows:
        name = results_name("exp_handcrafted_vs_learned", args.final)
        print(save_results(rows, name))
        print(plot(rows, config.RESULTS_DIR / f"{name}.png"))


if __name__ == "__main__":
    main()
