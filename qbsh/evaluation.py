"""Evaluation: metrics, K-fold cross-validation, saving results.

Owner: C.
  * Metrics, `evaluate` and `save_results` are implemented (shared, needed by everyone
    from day one). Keep their names and outputs.
  * K-fold cross-validation (11.10) is C's TODO. Until it exists, others tune on the
    fixed validation year (config.VAL_YEARS).

Metrics follow the MIREX QBSH task (top-1 / top-10 hit rate, mean reciprocal rank); top-5 is
reported as well.
"""
from __future__ import annotations

import csv
from typing import Callable, Iterator

import numpy as np

from . import config
from .contracts import N_SONGS, Classifier


# ---------------------------------------------------------------- metrics (implemented)

def rank_of_true(scores: np.ndarray, y: np.ndarray) -> np.ndarray:
    """1-based rank of the correct song in each row (ties count against the model)."""
    true = scores[np.arange(len(y)), y]
    return (scores >= true[:, None]).sum(axis=1)


def top_k_accuracy(scores: np.ndarray, y: np.ndarray, k: int = 1) -> float:
    """Fraction of queries whose correct song is among the k highest scores."""
    return float(np.mean(rank_of_true(scores, y) <= k))


def mean_reciprocal_rank(scores: np.ndarray, y: np.ndarray) -> float:
    """Mean of 1/rank of the correct song (1.0 = always ranked first)."""
    return float(np.mean(1.0 / rank_of_true(scores, y)))


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = N_SONGS) -> np.ndarray:
    """(n_classes, n_classes) counts; row = true song, column = predicted song."""
    cm = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def most_confused_pairs(cm: np.ndarray, k: int = 10) -> list[tuple[int, int, int]]:
    """The k largest off-diagonal entries of a confusion matrix.

    -> [(true_song, predicted_song, count), ...], largest count first. Directed: (3, 7) and
    (7, 3) are separate entries. Pairs with a zero count are not returned.
    """
    off = cm.copy()
    np.fill_diagonal(off, 0)
    order = np.argsort(-off, axis=None, kind="stable")[:k]
    rows, cols = np.unravel_index(order, off.shape)
    return [(int(r), int(c), int(off[r, c])) for r, c in zip(rows, cols) if off[r, c] > 0]


def score_report(scores: np.ndarray, y: np.ndarray) -> dict[str, float]:
    if np.isnan(scores).any():
        raise ValueError("scores contain NaN; did a feature step leave unvoiced frames unimputed?")
    return {"top1": top_k_accuracy(scores, y, 1),
            "top5": top_k_accuracy(scores, y, 5),
            "top10": top_k_accuracy(scores, y, 10),
            "mrr": mean_reciprocal_rank(scores, y)}


def evaluate(model: Classifier, X_train, y_train, X_test, y_test) -> dict[str, float]:
    """Fit on train, score on test -> {"top1", "top5", "top10", "mrr"}."""
    scores = model.fit(X_train, y_train).predict_scores(X_test)
    if scores.shape != (len(y_test), N_SONGS):
        raise ValueError(f"predict_scores must return (n, {N_SONGS}), got {scores.shape}")
    return score_report(scores, y_test)


def save_results(rows: list[dict], name: str) -> str:
    """Write a list of result dicts to results/<name>.csv and return the path."""
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.RESULTS_DIR / f"{name}.csv"
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return str(path)


# ---------------------------------------------------------------- K-fold CV (C: TODO)

def fold_assignment(n: int, k: int = 5, groups: np.ndarray | None = None,
                    seed: int = config.SEED) -> np.ndarray:
    """(n,) fold number 0..k-1 of every row; the assignment k_fold_indices uses.

    Without groups: a random permutation cut into k nearly equal parts.
    With groups: whole groups are dealt to folds, largest group first, each to the fold
    with the fewest rows so far (ties broken at random), so folds end up about the same size.
    """
    rng = np.random.default_rng(seed)
    if groups is None:
        fold = np.empty(n, dtype=int)
        fold[rng.permutation(n)] = np.arange(n) % k
        return fold
    groups = np.asarray(groups)
    if len(groups) != n:
        raise ValueError(f"groups has {len(groups)} entries, expected {n}")
    names, inverse, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    if len(names) < k:
        raise ValueError(f"only {len(names)} groups, cannot make {k} folds")
    order = rng.permutation(len(names))                  # random tie-break between equal sizes
    order = order[np.argsort(-sizes[order], kind="stable")]
    fold_of_group = np.empty(len(names), dtype=int)
    fold_size = np.zeros(k, dtype=int)
    for g in order:
        smallest = np.flatnonzero(fold_size == fold_size.min())
        f = int(rng.choice(smallest))
        fold_of_group[g] = f
        fold_size[f] += sizes[g]
    return fold_of_group[inverse]


def k_fold_indices(n: int, k: int = 5, groups: np.ndarray | None = None,
                   seed: int = config.SEED) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """11.10 K-fold cross-validation splits -> yields (train_idx, val_idx) k times.

    If `groups` is given (e.g. data.singer_id or data.year), all rows of one group
    must land in the same fold, so no singer is in both train and val.
    Every row is in exactly one val fold.
    """
    if k < 2:
        raise ValueError("k must be at least 2")
    fold = fold_assignment(n, k, groups, seed)
    for f in range(k):
        yield np.flatnonzero(fold != f), np.flatnonzero(fold == f)


def cross_validate(make_model: Callable[[], Classifier], X: np.ndarray, y: np.ndarray,
                   k: int = 5, groups: np.ndarray | None = None) -> dict[str, float]:
    """Average score_report over K folds. `make_model()` must return a fresh, unfitted model.

    Returns {"top1", "top5", "top10", "mrr"} averaged over folds, plus "top1_std".
    Use it to pick hyperparameters (number of PCA components, lambda, tree depth, ...)
    using the training years only.

    Also returns "<metric>_std" for every metric (standard deviation over the folds),
    so the report can give mean +- std as the experiment plan promises.
    """
    X, y = np.asarray(X), np.asarray(y)
    reports = [evaluate(make_model(), X[tr], y[tr], X[va], y[va])
               for tr, va in k_fold_indices(len(y), k, groups)]
    out = {}
    for key in reports[0]:
        vals = np.array([r[key] for r in reports])
        out[key] = float(vals.mean())
        out[f"{key}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
    return out


# ---------------------------------------------------------------- uncertainty and per-song results

def bootstrap_ci(scores: np.ndarray, y: np.ndarray, n_boot: int = 1000, alpha: float = 0.05,
                 seed: int = config.SEED) -> dict[str, float]:
    """95% (by default) bootstrap confidence interval of every metric in score_report.

    Resamples the scored queries with replacement n_boot times. Use it on the final
    test-year scores: -> {"top1_lo", "top1_hi", "top5_lo", ..., "mrr_hi"}.
    """
    ranks = rank_of_true(np.asarray(scores), np.asarray(y))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ranks), size=(n_boot, len(ranks)))
    r = ranks[idx]                                      # (n_boot, n)
    stats = {"top1": (r <= 1).mean(1), "top5": (r <= 5).mean(1),
             "top10": (r <= 10).mean(1), "mrr": (1.0 / r).mean(1)}
    out = {}
    for key, v in stats.items():
        out[f"{key}_lo"] = float(np.quantile(v, alpha / 2))
        out[f"{key}_hi"] = float(np.quantile(v, 1 - alpha / 2))
    return out


def per_song_accuracy(cm: np.ndarray) -> np.ndarray:
    """(n_classes,) top-1 accuracy of each true song from a confusion matrix; NaN if never scored."""
    support = cm.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(support > 0, np.diag(cm) / np.maximum(support, 1), np.nan)
