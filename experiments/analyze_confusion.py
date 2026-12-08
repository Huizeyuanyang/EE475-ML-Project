"""Confusion analysis: which songs get mistaken for which.          Owner: C

Question
    Which pairs of songs does each model confuse most often, and why?

Design
    Fit each model on the training years, take the top-1 prediction for every scored
    query, build the 48x48 confusion matrix (evaluation.confusion_matrix) and list its
    largest off-diagonal entries (evaluation.most_confused_pairs) with the song titles.
    Compare the lists across models. Use the fitted models' results from the experiment
    with the best setting; the settings below are the defaults.
    Also per-song top-1 accuracy against the number of training queries of that song
    (songs 1-10 have only 11-19 clips; plan v2 hypothesis F).
    Models that are still stubs are skipped and appear automatically once they work.

Output
    Song numbers in the CSVs are the corpus file numbers 1-48 (00012.pv -> 12), not the 0-based labels.
    results/confusion_pairs_{val,test}.csv
        (model, true_song, true_title, predicted_song, predicted_title, count)
    results/confusion_per_song_{val,test}.csv
        (model, song, title, n_train, n_scored, top1)
    results/figures/confusion_matrix_<model>_*.png, confusion_per_song_*.png
    The "why" (similar openings, similar melodic contour, too few training clips, ...) is
    written up by hand in the report from these rows and the songs' MIDI files.

Run
    python -m experiments.analyze_confusion [--final]
"""
import numpy as np

from qbsh.baselines import NearestCentroid, NearestQuery
from qbsh.data import load_song_titles
from qbsh.evaluation import confusion_matrix, most_confused_pairs, per_song_accuracy, save_results
from qbsh.features import KeyNormalizer, impute_unvoiced
from qbsh.linear import SoftmaxRegression
from qbsh.nonlinear import MLPClassifier
from qbsh.pipeline import FunctionStep, Pipeline

from .common import load_split, parse_args, results_name, run_or_skip
from .part_c_utils import hand_steps, plt, save_fig

TOP_PAIRS = 10


def contour_steps():
    return [KeyNormalizer("median"), FunctionStep(impute_unvoiced)]


MODELS = {
    "nearest_query": lambda: Pipeline(contour_steps(), NearestQuery()),
    "nearest_centroid_hand": lambda: Pipeline(hand_steps(), NearestCentroid()),
    "softmax": lambda: Pipeline(hand_steps(), SoftmaxRegression()),
    "mlp": lambda: Pipeline(hand_steps(), MLPClassifier()),
}


def analyze(name, model, train, target, titles):
    pred = np.argmax(model.fit(train.pitch, train.song_id).predict_scores(target.pitch), axis=1)
    cm = confusion_matrix(target.song_id, pred)
    pairs = [{"model": name, "true_song": t + 1, "true_title": titles[t],
              "predicted_song": p + 1, "predicted_title": titles[p], "count": n}
             for t, p, n in most_confused_pairs(cm, TOP_PAIRS)]
    n_train = np.bincount(train.song_id, minlength=len(titles))
    acc = per_song_accuracy(cm)
    per_song = [{"model": name, "song": s + 1, "title": titles[s], "n_train": int(n_train[s]),
                 "n_scored": int(cm[s].sum()), "top1": float(acc[s])}
                for s in range(len(titles)) if cm[s].sum() > 0]
    return cm, pairs, per_song


def plot_confusion(name, cm, final):
    p = plt()
    fig, ax = p.subplots(figsize=(5.2, 4.6))
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ticks = np.arange(0, 48, 5)
    ax.set(xticks=ticks, xticklabels=ticks + 1, yticks=ticks, yticklabels=ticks + 1,
           xlabel="predicted song", ylabel="true song", title=f"Confusion matrix ({name}, row-normalized)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    save_fig(fig, f"confusion_matrix_{name}", final)


def plot_per_song(per_song_rows, final):
    p = plt()
    fig, ax = p.subplots(figsize=(5.5, 3.8))
    names = list(dict.fromkeys(r["model"] for r in per_song_rows))
    for k, name in enumerate(names):
        rr = [r for r in per_song_rows if r["model"] == name]
        offset = (k - (len(names) - 1) / 2) * 0.6          # small horizontal dodge so models don't hide each other
        ax.scatter([r["n_train"] + offset for r in rr], [r["top1"] for r in rr], s=14, alpha=0.75, label=name)
    ax.set(xlabel="training queries of the song", ylabel="top-1 accuracy of the song",
           title="Per-song accuracy vs. amount of training data")
    ax.legend(fontsize=7)
    save_fig(fig, "confusion_per_song", final)


def main():
    args = parse_args(__doc__)
    train, target = load_split(args.final)
    titles = load_song_titles()
    pair_rows, song_rows = [], []
    for name, make_model in MODELS.items():
        def run(name=name, make_model=make_model):
            cm, pairs, per_song = analyze(name, make_model(), train, target, titles)
            plot_confusion(name, cm, args.final)
            song_rows.extend(per_song)
            return pairs
        pair_rows += run_or_skip(name, run)
    if pair_rows:
        print(save_results(pair_rows, results_name("confusion_pairs", args.final)))
    if song_rows:
        print(save_results(song_rows, results_name("confusion_per_song", args.final)))
        plot_per_song(song_rows, args.final)


if __name__ == "__main__":
    main()
