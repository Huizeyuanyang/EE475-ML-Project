"""Features x models table: which representation and which matcher work best together?

Owner: B (added to the original plan, so every model is compared on every representation
in one place; the per-member experiments each vary only one factor).

Design
    Rows (feature representation, all after KeyNormalizer("median") and fit on train only):
        raw contour     impute_unvoiced -> StandardScaler                    (A; 250 numbers)
        histogram       pitch + interval histograms -> StandardScaler        (C)
        hand-designed   HandDesignedFeatures -> StandardScaler               (A; includes C's
                        histograms once they exist, contour statistics only until then)
    Columns (matcher):
        nearest_query   no learning: closest training query by Euclidean distance (baselines)
        softmax         linear: softmax regression, own gradient descent (B, linear.py)
        mlp             nonlinear: fully connected network (D, nonlinear.py)
        svm_rbf         nonlinear: RBF kernel SVM (kernel_tree.py)
        random_forest   nonlinear: random forest (kernel_tree.py)
        majority_vote   ensemble of the columns above (ensemble.py); the MLP joins the vote
                        automatically once D's PR is merged (see the "voters" column)
    A cell whose code is not merged yet (C's histograms, D's MLP) is written as
    status=pending with no numbers. Rerun once they land; nothing else needs to change.

Output
    results/exp_feature_model_table_{val,test}.csv  (features, model, status, top1, top5, top10, mrr)
    results/exp_feature_model_table_{val,test}.md   top-1 / top-5 grid for the report

Run
    python -m experiments.exp_feature_model_table [--final]
"""
import numpy as np

from qbsh import config
from qbsh.baselines import NearestQuery
from qbsh.ensemble import MajorityVote
from qbsh.evaluation import evaluate, save_results
from qbsh.features import HandDesignedFeatures, KeyNormalizer, StandardScaler, impute_unvoiced
from qbsh.histograms import pitch_histogram
from qbsh.kernel_tree import KernelSVM, RandomForest
from qbsh.linear import SoftmaxRegression
from qbsh.nonlinear import MLPClassifier
from qbsh.pipeline import FunctionStep, Pipeline

from .common import load_split, parse_args, results_name


def histograms_available() -> bool:
    try:
        pitch_histogram(np.zeros((1, 2)))
        return True
    except NotImplementedError:
        return False


def feature_steps(representation: str, use_hist: bool):
    key = KeyNormalizer("median")
    if representation == "raw contour":
        return [key, FunctionStep(impute_unvoiced), StandardScaler()]
    if representation == "histogram":
        return [key, HandDesignedFeatures(use_stats=False), StandardScaler()]
    if representation == "hand-designed":
        return [key, HandDesignedFeatures(use_pitch_hist=use_hist, use_interval_hist=use_hist),
                StandardScaler()]
    raise ValueError(representation)


REPRESENTATIONS = ("raw contour", "histogram", "hand-designed")

# Softmax step size and lambda per representation, picked on the validation year
# (experiments/exp_softmax_lambda.py); other settings also picked on the validation year.
SOFTMAX = {"raw contour": dict(alpha=0.1, lam=1e-3),
           "histogram": dict(alpha=1.0, lam=1e-3),
           "hand-designed": dict(alpha=1.0, lam=1e-4)}

MODELS = {
    "nearest_query": lambda rep: NearestQuery(),
    "softmax": lambda rep: SoftmaxRegression(max_its=500, **SOFTMAX[rep]),
    "mlp": lambda rep: MLPClassifier(),
    "svm_rbf": lambda rep: KernelSVM(C=10.0),
    "random_forest": lambda rep: RandomForest(n_trees=500),
}
VOTERS = list(MODELS)
MODELS["majority_vote"] = lambda rep: MajorityVote([(m, lambda m=m: MODELS[m](rep)) for m in VOTERS])


def run_cell(train, target, representation, model_name, use_hist) -> dict:
    row = {"features": representation, "model": model_name}
    if representation == "hand-designed":
        row["note"] = "stats + histograms" if use_hist else "contour stats only (histograms pending)"
    model = MODELS[model_name](representation)
    try:
        scores = evaluate(Pipeline(feature_steps(representation, use_hist), model),
                          train.pitch, train.song_id, target.pitch, target.song_id)
    except NotImplementedError as e:
        print(f"  pending  {representation:14s} {model_name:14s} ({e})")
        return {**row, "status": "pending", "pending_on": str(e)}
    print(f"  done     {representation:14s} {model_name:14s} "
          + "  ".join(f"{k}={v:.3f}" for k, v in scores.items()))
    if isinstance(model, MajorityVote):
        row["voters"] = "+".join(model.voters_)
    return {**row, "status": "done", **scores}


def markdown_table(rows: list[dict]) -> str:
    """Top-1 / top-5 grid: one row per representation, one column per model."""
    models = list(MODELS)
    lines = ["| features | " + " | ".join(models) + " |",
             "|---|" + "---|" * len(models)]
    for rep in REPRESENTATIONS:
        cells = []
        for m in models:
            r = next(r for r in rows if r["features"] == rep and r["model"] == m)
            cells.append(f"{r['top1']:.3f} / {r['top5']:.3f}" if r["status"] == "done" else "pending")
        lines.append(f"| {rep} | " + " | ".join(cells) + " |")
    return "Top-1 / Top-5\n\n" + "\n".join(lines) + "\n"


def main():
    args = parse_args(__doc__)
    train, target = load_split(args.final)
    use_hist = histograms_available()
    rows = [run_cell(train, target, rep, m, use_hist) for rep in REPRESENTATIONS for m in MODELS]
    name = results_name("exp_feature_model_table", args.final)
    print(save_results(rows, name))
    table = markdown_table(rows)
    path = config.RESULTS_DIR / f"{name}.md"
    path.write_text(table, encoding="utf-8")
    print(table)
    print(path)


if __name__ == "__main__":
    main()
