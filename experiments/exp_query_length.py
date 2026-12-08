"""Experiment B: query length.          Owner: B

Question
    How much of a song does someone need to hum before it can be identified,
    and does the linear model degrade differently from the nonlinear one as
    queries get shorter?

Design
    Crop every query to its first L seconds, L = 1..8 (data.crop).
    Two protocols:
        matched:    train and score on L-second queries
        full_train: train on full 8 s queries, score on L-second ones
                    (needs length-independent features, i.e. A's HandDesignedFeatures;
                    skipped while the RawPitch placeholder is in use)
    Models: softmax regression (full batch and mini-batch), D's MLP,
    against the non-learned similarity baseline (NearestQuery) and the nearest-centroid reference.
    Optional part 2: cost history of full-batch vs mini-batch gradient descent on one
    setting (plot cost vs iteration, as in the book).

Output
    results/exp_query_length_{val,test}.csv  (protocol, seconds, model, top1, top5, top10, mrr)
    results/exp_query_length_{val,test}.png  top-1 vs seconds, one line per model, one panel per protocol
    results/exp_query_length_cost_{val,test}.png  cost history, full-batch GD vs mini-batch (8 s, hand features)

Settings
    Features: KeyNormalizer("median") -> HandDesignedFeatures -> StandardScaler (A).
    C's histograms are still stubs, so HandDesignedFeatures runs with them switched off
    (USE_HISTOGRAMS below; set it to True once histograms.py exists, then rerun).
    Softmax step sizes were picked on the validation year: full-batch GD alpha=1.0, 500 steps;
    mini-batch alpha=0.1, batch 64, 100 epochs.
    D's MLP is skipped (printed as "skip") until it is merged.

Run
    python -m experiments.exp_query_length [--final]
"""
from qbsh import config
from qbsh.baselines import NearestCentroid, NearestQuery
from qbsh.data import crop
from qbsh.evaluation import evaluate, save_results
from qbsh.features import HandDesignedFeatures, KeyNormalizer, StandardScaler
from qbsh.linear import SoftmaxRegression
from qbsh.nonlinear import MLPClassifier
from qbsh.pipeline import Pipeline

from .common import load_split, parse_args, results_name, run_or_skip

SECONDS = (1, 2, 3, 4, 5, 6, 7, 8)

# C's pitch/interval histograms are part of HandDesignedFeatures but are still stubs.
# TODO(B): set to True once histograms.py is implemented, then rerun.
USE_HISTOGRAMS = False

MODELS = {
    "nearest_query (baseline, no learning)": NearestQuery,
    "nearest_centroid (reference)": NearestCentroid,
    "softmax_gd": lambda: SoftmaxRegression(alpha=1.0, max_its=500),
    "softmax_minibatch": lambda: SoftmaxRegression(alpha=0.1, max_its=100, batch_size=64),
    "mlp": MLPClassifier,
}


def make_features():
    return [KeyNormalizer("median"),
            HandDesignedFeatures(use_pitch_hist=USE_HISTOGRAMS, use_interval_hist=USE_HISTOGRAMS),
            StandardScaler()]


LENGTH_INDEPENDENT = True    # HandDesignedFeatures has the same size for any query length


def _save(fig, name: str) -> str:
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.RESULTS_DIR / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return str(path)


def plot_results(rows: list[dict], name: str) -> str:
    """Top-1 vs query length, one line per model, one panel per protocol."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    protocols = list(dict.fromkeys(r["protocol"] for r in rows))
    models = list(dict.fromkeys(r["model"] for r in rows))
    fig, axes = plt.subplots(1, len(protocols), figsize=(5.5 * len(protocols), 4), squeeze=False)
    titles = {"matched": "Train and test on L-second queries",
              "full_train": "Train on 8 s, test on L-second queries"}
    for ax, protocol in zip(axes[0], protocols):
        for model in models:
            pts = sorted((r["seconds"], r["top1"]) for r in rows
                         if r["protocol"] == protocol and r["model"] == model)
            if pts:
                ax.plot(*zip(*pts), marker="o", label=model)
        ax.axhline(1 / 48, color="gray", ls=":", lw=1, label="chance (1/48)")
        ax.set_xticks(SECONDS)
        ax.set_ylim(0, 1)
        ax.set_xlabel("query length L (seconds)")
        ax.set_ylabel("top-1 accuracy")
        ax.set_title(titles.get(protocol, protocol))
        ax.legend(fontsize=8)
    path = _save(fig, name)
    plt.close(fig)
    return path


def plot_cost_histories(train, name: str) -> str:
    """Part 2: cost per pass through the training data, full-batch GD vs mini-batch (book style)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    X = train.pitch
    for step in make_features():                 # fit on the training years only
        X = step.fit(X, train.song_id).transform(X)
    runs = {"full batch, alpha=1.0": SoftmaxRegression(alpha=1.0, max_its=100),
            "full batch, alpha=0.1": SoftmaxRegression(alpha=0.1, max_its=100),
            "mini-batch 64, alpha=0.1": SoftmaxRegression(alpha=0.1, max_its=100, batch_size=64)}
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, model in runs.items():
        hist = model.fit(X, train.song_id).cost_history_
        # GD history starts at w0 (pass 0); mini-batch logs the cost after each epoch (pass 1, 2, ...)
        start = 1 if model.batch_size is not None else 0
        ax.plot(range(start, start + len(hist)), hist, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("passes through the training data\n"
                  "(full batch: 1 step = 1 pass; mini-batch: 1 epoch = 1 pass)")
    ax.set_ylabel("cost (cross entropy + L2)")
    ax.set_title("Softmax training cost, 8 s queries")
    ax.legend()
    path = _save(fig, name)
    plt.close(fig)
    return path


def main():
    args = parse_args(__doc__)
    train, target = load_split(args.final)
    protocols = ["matched"] + (["full_train"] if LENGTH_INDEPENDENT else [])
    rows = []
    for protocol in protocols:
        for seconds in SECONDS:
            X_te = crop(target.pitch, seconds)
            X_tr = crop(train.pitch, seconds) if protocol == "matched" else train.pitch
            for name, make_model in MODELS.items():
                rows += run_or_skip(
                    f"{protocol}/{seconds}s/{name}",
                    lambda: {"protocol": protocol, "seconds": seconds, "model": name,
                             **evaluate(Pipeline(make_features(), make_model()),
                                        X_tr, train.song_id, X_te, target.song_id)})
    if rows:
        name = results_name("exp_query_length", args.final)
        print(save_results(rows, name))
        print(plot_results(rows, name))
    print(plot_cost_histories(train, results_name("exp_query_length_cost", args.final)))


if __name__ == "__main__":
    main()
