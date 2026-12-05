"""Softmax regularization: choose the L2 strength lambda on the validation year.          Owner: B

Question
    How much L2 regularization (lam * ||W[1:]||^2, the bias row is not penalized) does
    softmax regression need, and does the answer depend on the representation?

Design
    For each representation (raw contour, hand-designed features) and each lambda in LAMBDAS:
    fit on the training years, score on the validation year. The lambda with the best
    validation top-1 (MRR, then the larger lambda, breaks ties) is the one to use.
    Note: with a fixed step alpha, gradient descent diverges once alpha * 2 * lambda >= 2
    (the L2 term alone flips W's sign every step), so lambda = 1 with alpha = 1 fails by
    design; that row shows what too strong a penalty plus too large a step does.
    The training years and the validation year never share a singer (split by year),
    so this is a simple held-out validation split; no K-fold CV needed.
    With --final the lambda is still chosen on the validation year, and the chosen
    setting (only) is then scored once on the test years.

Output
    results/exp_softmax_lambda_{val,test}.csv  (representation, lam, split, top1, top5, top10, mrr, train_top1)
    results/exp_softmax_lambda_{val,test}.png  validation and training top-1 vs lambda

Run
    python -m experiments.exp_softmax_lambda [--final]
"""
from qbsh import config
from qbsh.data import load_queries, year_split
from qbsh.evaluation import save_results, score_report
from qbsh.features import HandDesignedFeatures, KeyNormalizer, StandardScaler, impute_unvoiced
from qbsh.linear import SoftmaxRegression
from qbsh.pipeline import FunctionStep, Pipeline

from .common import parse_args, results_name

LAMBDAS = (0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)

# Step size per representation, picked on the validation year with lam = 1e-3.
REPRESENTATIONS = {
    "raw contour": (lambda: [KeyNormalizer("median"), FunctionStep(impute_unvoiced), StandardScaler()], 0.1),
    "hand-designed": (lambda: [KeyNormalizer("median"),
                               HandDesignedFeatures(use_pitch_hist=False, use_interval_hist=False),
                               StandardScaler()], 1.0),
}


def fit(train, representation, lam):
    make_steps, alpha = REPRESENTATIONS[representation]
    return Pipeline(make_steps(), SoftmaxRegression(alpha=alpha, max_its=500, lam=lam)).fit(
        train.pitch, train.song_id)


def plot(rows, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    for rep in REPRESENTATIONS:
        pts = [r for r in rows if r["representation"] == rep and r["split"] == "val"]
        x = [max(r["lam"], 1e-5) for r in pts]          # lam = 0 drawn at 1e-5 on the log axis
        line, = ax.plot(x, [r["top1"] for r in pts], marker="o", label=f"{rep} (validation)")
        ax.plot(x, [r["train_top1"] for r in pts], ls="--", color=line.get_color(),
                label=f"{rep} (training)")
    ax.set_xscale("log")
    ax.set_xlabel("lambda (L2 strength; leftmost point = 0)")
    ax.set_ylabel("top-1 accuracy")
    ax.set_ylim(0, 1.02)
    ax.set_title("Softmax regression: choosing lambda")
    ax.legend(fontsize=8)
    fig.tight_layout()
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.RESULTS_DIR / f"{name}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def main():
    args = parse_args(__doc__)
    train, val, test = year_split(load_queries())
    rows = []
    for rep in REPRESENTATIONS:
        for lam in LAMBDAS:
            model = fit(train, rep, lam)
            row = {"representation": rep, "lam": lam, "split": "val",
                   **score_report(model.predict_scores(val.pitch), val.song_id),
                   "train_top1": score_report(model.predict_scores(train.pitch), train.song_id)["top1"]}
            print(f"  {rep:14s} lam={lam:<7g} val top1={row['top1']:.3f} mrr={row['mrr']:.3f} "
                  f"train top1={row['train_top1']:.3f}")
            rows.append(row)
        best = max((r for r in rows if r["representation"] == rep), key=lambda r: (r["top1"], r["mrr"], r["lam"]))
        print(f"  -> {rep}: chosen lam = {best['lam']:g}")
        if args.final:
            model = fit(train, rep, best["lam"])
            row = {"representation": rep, "lam": best["lam"], "split": "test (chosen lam)",
                   **score_report(model.predict_scores(test.pitch), test.song_id)}
            print(f"  {rep:14s} TEST top1={row['top1']:.3f} mrr={row['mrr']:.3f}")
            rows.append(row)
    name = results_name("exp_softmax_lambda", args.final)
    print(save_results(rows, name))
    print(plot(rows, name))


if __name__ == "__main__":
    main()
