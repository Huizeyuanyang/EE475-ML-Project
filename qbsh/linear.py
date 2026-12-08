"""The linear classifier: multi-class softmax regression.

Owner: B.
Course methods: multi-class softmax / categorical cross entropy 7.5,
L2 regularization, gradient descent 3.5 and mini-batch learning 7.8 (via optimizers.py).
Owned experiment: query length (experiments/exp_query_length.py).

Scope: the team uses one linear model (this one) and one nonlinear model
(nonlinear.MLPClassifier).

Inputs are feature matrices X (n, d) with no NaN, already standard-normalized.
Weights include a bias: use add_bias(X) so W[0] is the intercept row.
The cost returns (cost, grad) so it plugs straight into optimizers.py.
"""
from __future__ import annotations

import numpy as np

from .contracts import N_SONGS, Classifier
from .optimizers import gradient_descent, minibatch_gradient_descent


def add_bias(X: np.ndarray) -> np.ndarray:
    """(n, d) -> (n, d + 1) with a leading column of ones."""
    return np.hstack([np.ones((X.shape[0], 1)), X])


def categorical_cross_entropy(W, Xb, y, lam: float = 0.0):
    """7.5 Categorical cross entropy (multi-class softmax): mean[-log softmax(x W)_y] + lam * ||W[1:]||^2.

    W (d+1, K), Xb (n, d+1), y (n,) ints -> (cost, grad (d+1, K)).
    Subtract the row max before exponentiating.

    Gradient (derived by hand, no autograd): with P = softmax(Xb W) and Y the one-hot labels,
        d/dW mean[-log P_y] = Xb^T (P - Y) / n,   d/dW lam ||W[1:]||^2 = 2 lam W (bias row 0 excluded).
    """
    n = Xb.shape[0]
    Z = Xb @ W                                       # (n, K) scores x^T w_c for every class c
    Z = Z - Z.max(axis=1, keepdims=True)             # same softmax, no overflow in exp
    log_P = Z - np.log(np.exp(Z).sum(axis=1, keepdims=True))
    rows = np.arange(n)
    reg = W[1:]
    cost = -np.mean(log_P[rows, y]) + lam * np.sum(reg ** 2)

    G = np.exp(log_P)                                # P
    G[rows, y] -= 1.0                                # P - Y
    grad = Xb.T @ G / n
    grad[1:] += 2.0 * lam * reg
    return float(cost), grad


class SoftmaxRegression(Classifier):
    """7.5 Multi-class softmax regression with categorical cross entropy.

    batch_size=None -> full-batch gradient descent; an int -> mini-batch (7.8).
    W has shape (d+1, N_SONGS). This is the default classifier in A's and C's
    experiments, so finish it first. Songs absent from training get -inf.

    max_its = gradient steps for full batch, epochs for mini-batch.
    After fit: W_ (d+1, N_SONGS) and cost_history_ (for the book-style cost plots).
    """

    def __init__(self, alpha: float = 0.1, max_its: int = 500, lam: float = 1e-3,
                 batch_size: int | None = None, seed: int = 0):
        self.alpha, self.max_its, self.lam = alpha, max_its, lam
        self.batch_size, self.seed = batch_size, seed

    def fit(self, X, y):
        Xb = add_bias(np.asarray(X, dtype=float))
        y = np.asarray(y, dtype=int)
        W0 = np.zeros((Xb.shape[1], N_SONGS))
        if self.batch_size is None:
            cost = lambda W: categorical_cross_entropy(W, Xb, y, self.lam)  # noqa: E731
            self.W_, self.cost_history_ = gradient_descent(cost, W0, self.alpha, self.max_its)
        else:
            batch = lambda W, idx: categorical_cross_entropy(W, Xb[idx], y[idx], self.lam)  # noqa: E731
            self.W_, self.cost_history_ = minibatch_gradient_descent(
                batch, W0, len(y), self.batch_size, self.alpha, self.max_its, self.seed)
        self.seen_ = np.isin(np.arange(N_SONGS), y)
        return self

    def predict_scores(self, X):
        scores = add_bias(np.asarray(X, dtype=float)) @ self.W_
        scores[:, ~self.seen_] = -np.inf             # unseen songs never outrank seen ones
        return scores
