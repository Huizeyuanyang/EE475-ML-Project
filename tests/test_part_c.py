"""Extra checks for C's code beyond the contract tests (synthetic data, no corpus needed)."""
import numpy as np

from qbsh.baselines import NearestCentroid
from qbsh.contracts import N_SONGS
from qbsh.evaluation import (bootstrap_ci, confusion_matrix, cross_validate, fold_assignment,
                             k_fold_indices, per_song_accuracy, score_report)
from qbsh.histograms import interval_histogram, pitch_histogram
from qbsh.reduction import PCA, KMeans, cluster_purity, random_purity


# ---------------------------------------------------------------- histograms

def test_pitch_histogram_bins_and_edges():
    p = np.array([[0.0, 0.0, np.nan, 12.0, 50.0, -50.0]])
    h = pitch_histogram(p, n_bins=25)
    assert np.isclose(h.sum(), 1)
    assert np.isclose(h[0, 12], 2 / 5)                  # two frames at 0 -> middle bin
    assert np.isclose(h[0, 24], 2 / 5)                  # 12 and the clipped 50 -> last bin
    assert np.isclose(h[0, 0], 1 / 5)                   # clipped -50 -> first bin


def test_histograms_of_silent_query_still_sum_to_one():
    p = np.full((1, 30), np.nan)
    assert np.isclose(pitch_histogram(p).sum(), 1)
    ih = interval_histogram(p, max_interval=12)
    assert np.isclose(ih.sum(), 1) and ih[0, 12] == 1


def test_interval_histogram_counts_notes_not_frames():
    # held note 60 (5 frames) -> 62 (5 frames), gap, 62 again (repeated note), -> 57
    p = np.array([[60] * 5 + [62] * 5 + [np.nan] * 3 + [62] * 4 + [57] * 4], dtype=float)
    ih = interval_histogram(p, max_interval=12)
    expected = np.zeros(25)
    expected[12 + 2] = expected[12 + 0] = expected[12 - 5] = 1 / 3
    assert np.allclose(ih[0], expected)
    assert np.allclose(interval_histogram(p + 3.37), ih)    # any shift, not only whole semitones


# ---------------------------------------------------------------- cross-validation

def test_group_folds_are_balanced_and_deterministic():
    rng = np.random.default_rng(1)
    groups = np.repeat(np.arange(150), rng.integers(5, 40, 150))
    f1, f2 = fold_assignment(len(groups), 5, groups), fold_assignment(len(groups), 5, groups)
    assert np.array_equal(f1, f2)
    sizes = np.bincount(f1)
    assert sizes.max() - sizes.min() <= 40                     # within one group's size
    for g in np.unique(groups):
        assert len(set(f1[groups == g])) == 1


def test_k_fold_without_groups_covers_every_row_once():
    seen = np.concatenate([va for _, va in k_fold_indices(23, k=4)])
    assert sorted(seen) == list(range(23))


def test_cross_validate_reports_std():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 4)) + np.repeat(np.eye(4) * 6, 30, axis=0)
    y = np.repeat(np.arange(4), 30)
    out = cross_validate(NearestCentroid, X, y, k=4, groups=np.arange(120) // 3)
    assert {"top1", "top1_std", "mrr", "mrr_std"} <= set(out)
    assert out["top1"] > 0.95 and out["top1_std"] >= 0


# ---------------------------------------------------------------- uncertainty and per-song

def test_bootstrap_ci_brackets_the_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, N_SONGS, 500)
    scores = rng.normal(size=(500, N_SONGS))
    scores[np.arange(500), y] += 1.5
    point, ci = score_report(scores, y), bootstrap_ci(scores, y, n_boot=500)
    for key in ("top1", "top5", "top10", "mrr"):
        assert ci[f"{key}_lo"] <= point[key] <= ci[f"{key}_hi"]
    assert ci["top1_hi"] - ci["top1_lo"] < 0.15


def test_per_song_accuracy():
    cm = confusion_matrix(np.array([0, 0, 1, 1, 1]), np.array([0, 1, 1, 1, 0]), n_classes=3)
    acc = per_song_accuracy(cm)
    assert np.isclose(acc[0], 0.5) and np.isclose(acc[1], 2 / 3) and np.isnan(acc[2])


# ---------------------------------------------------------------- PCA and K-means

def test_pca_matches_covariance_eigendecomposition():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 6)) @ rng.normal(size=(6, 6))
    pca = PCA(3).fit(X)
    evals, evecs = np.linalg.eigh(np.cov(X, rowvar=False))
    order = np.argsort(evals)[::-1][:3]
    assert np.allclose(pca.explained_variance_, evals[order])
    assert np.allclose(np.abs(pca.components_ @ evecs[:, order]), np.eye(3), atol=1e-6)
    assert np.isclose(PCA().fit(X).explained_variance_ratio_.sum(), 1)


def test_kmeans_inertia_never_worse_with_more_restarts():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    one = KMeans(n_clusters=6, n_init=1, seed=3).fit(X)
    many = KMeans(n_clusters=6, n_init=8, seed=3).fit(X)
    assert many.inertia_ <= one.inertia_ + 1e-9
    d = many.transform(X)
    assert np.isclose((d.min(axis=1) ** 2).sum(), many.inertia_)


def test_random_purity_is_a_low_baseline():
    y = np.repeat(np.arange(10), 20)
    assert random_purity(np.full(10, 20), y) < 0.35
    assert cluster_purity(y, y) == 1.0
