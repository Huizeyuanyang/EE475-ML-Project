"""Dimensionality reduction and clustering.

Owner: C (together with K-fold CV in evaluation.py).
Course methods: PCA 8.3, K-means 8.5.
Owned experiment: dimensionality reduction (experiments/exp_dimred.py).

All of these are Transformers: fit on TRAIN only, then transform train/val/test.
"""
from __future__ import annotations

import numpy as np

from .contracts import Transformer


def _sq_dists(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    """(n, k) squared Euclidean distances between the rows of X and the rows of C."""
    d2 = (X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None, :]
    return np.maximum(d2, 0.0)          # round-off can make tiny negatives


class PCA(Transformer):
    """8.3 Principal component analysis.

    fit: center X (store mean_), eigendecompose the covariance (or SVD of centered X).
    Sets components_ (n_components, d), explained_variance_ (n_components,),
    explained_variance_ratio_ (n_components,), sorted largest first.
    transform: (X - mean_) @ components_.T -> (n, n_components).
    n_components=None keeps all d.

    Implemented with the SVD of the centered data, which gives the same principal
    directions as the eigenvectors of the covariance matrix (8.3) but is more accurate.
    explained_variance_ratio_ is relative to the TOTAL variance (all directions), so its
    cumulative sum is the curve used to choose n_components. Each component's sign is
    fixed (largest-magnitude entry positive) so results don't flip between runs.
    """

    def __init__(self, n_components: int | None = None):
        self.n_components = n_components

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        n, d = X.shape
        self.mean_ = X.mean(axis=0)
        _, S, Vt = np.linalg.svd(X - self.mean_, full_matrices=False)
        var = S ** 2 / max(n - 1, 1)
        total = var.sum()
        m = min(n, d) if self.n_components is None else self.n_components
        if not 1 <= m <= min(n, d):
            raise ValueError(f"n_components={self.n_components} must be between 1 and {min(n, d)}")
        comps = Vt[:m]
        signs = np.sign(comps[np.arange(m), np.argmax(np.abs(comps), axis=1)])
        self.components_ = comps * np.where(signs == 0, 1.0, signs)[:, None]
        self.explained_variance_ = var[:m]
        self.explained_variance_ratio_ = var[:m] / total if total > 0 else np.zeros(m)
        self.n_components_ = m
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mean_) @ self.components_.T

    def inverse_transform(self, Z):
        """(n, n_components) -> (n, d) reconstruction."""
        return np.asarray(Z, dtype=float) @ self.components_ + self.mean_


class KMeans(Transformer):
    """8.5 K-means clustering.

    fit: sets centroids_ (k, d), labels_ (n,), inertia_ (sum of squared distances).
    predict(X) -> (n,) index of the nearest centroid.
    transform(X) -> (n, k) distances to every centroid (usable as features).
    Use several restarts (n_init) and keep the lowest inertia.

    Lloyd's algorithm as in 8.5: alternate (1) assign every point to its nearest
    centroid and (2) move each centroid to the mean of its points, until the
    assignments stop changing or max_its is reached. Each restart starts from k
    distinct training points chosen at random. A cluster that becomes empty is
    restarted at the point farthest from its current centroid.
    """

    def __init__(self, n_clusters: int = 48, max_its: int = 100, n_init: int = 5, seed: int = 0):
        self.n_clusters, self.max_its, self.n_init, self.seed = n_clusters, max_its, n_init, seed

    def _lloyd(self, X, rng):
        k = self.n_clusters
        C = X[rng.choice(len(X), size=k, replace=False)].copy()
        labels = None
        for it in range(self.max_its):
            d2 = _sq_dists(X, C)
            new = np.argmin(d2, axis=1)
            if labels is not None and np.array_equal(new, labels):
                break
            labels = new
            dist = d2[np.arange(len(X)), labels].copy()
            for j in range(k):
                members = labels == j
                if members.any():
                    C[j] = X[members].mean(axis=0)
                else:                                   # empty cluster: reseed it
                    far = int(np.argmax(dist))
                    dist[far] = -1.0                    # don't reuse it for another empty cluster
                    C[j] = X[far]
                    labels[far] = j
        d2 = _sq_dists(X, C)
        labels = np.argmin(d2, axis=1)
        return C, labels, float(d2[np.arange(len(X)), labels].sum()), it + 1

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        if len(X) < self.n_clusters:
            raise ValueError(f"{len(X)} points cannot form {self.n_clusters} clusters")
        rng = np.random.default_rng(self.seed)
        best = None
        for _ in range(self.n_init):
            run = self._lloyd(X, rng)
            if best is None or run[2] < best[2]:
                best = run
        self.centroids_, self.labels_, self.inertia_, self.n_iter_ = best
        return self

    def predict(self, X):
        return np.argmin(_sq_dists(np.asarray(X, dtype=float), self.centroids_), axis=1)

    def transform(self, X):
        return np.sqrt(_sq_dists(np.asarray(X, dtype=float), self.centroids_))


def cluster_purity(clusters: np.ndarray, y: np.ndarray) -> float:
    """Fraction of points whose cluster's majority song equals their own song (1.0 = pure)."""
    clusters, y = np.asarray(clusters), np.asarray(y)
    if len(clusters) == 0:
        return 0.0
    _, c_idx = np.unique(clusters, return_inverse=True)
    _, y_idx = np.unique(y, return_inverse=True)
    table = np.zeros((c_idx.max() + 1, y_idx.max() + 1), dtype=int)
    np.add.at(table, (c_idx, y_idx), 1)
    return float(table.max(axis=1).sum() / len(y))


def random_purity(cluster_sizes: np.ndarray, y: np.ndarray, n_repeats: int = 20, seed: int = 0) -> float:
    """Purity of a random clustering with the same cluster sizes (the baseline for cluster_purity).

    Purity is never 0 even for random clusters (each cluster has *some* majority song),
    so K-means purity is only meaningful next to this number.
    """
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    clusters = np.repeat(np.arange(len(cluster_sizes)), cluster_sizes)
    return float(np.mean([cluster_purity(clusters, rng.permutation(y)) for _ in range(n_repeats)]))
