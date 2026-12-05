"""The nonlinear classifier: a fully connected neural network.

Owner: D.
Course methods: fully connected neural networks Ch. 13
(batch normalization 13.6, early stopping 13.7), trained with mini-batches (7.8)
and categorical cross entropy (7.5).
Owned experiment: hand-designed vs learned features
(experiments/exp_handcrafted_vs_learned.py).

Scope: the team uses one linear model (linear.SoftmaxRegression) and one
nonlinear model (this one).

The network follows the book's implementation in Section 13.2.6
(network_initializer, feature_transforms, model), and like the book it gets
gradients from autograd (13.4, Appendix B.10.2) instead of hand-written backprop.
One difference: points are ROWS of x (the team's convention), so the book's
`np.dot(a.T, W[1:])` becomes `a @ W[1:]`.
It follows contracts.Classifier, so it drops into the same Pipeline and
evaluation code as B's linear model.
"""
from __future__ import annotations

import autograd.numpy as np          # NumPy wrapped so autograd can differentiate it
from autograd import grad as compute_grad

from .contracts import N_SONGS, Classifier

EPS = 1e-5      # keeps the standard deviation in batch normalization away from 0


# ======================================================== 13.2.6 the network

def activation(v):
    """ReLU."""
    return np.maximum(0, v)


def network_initializer(layer_sizes, scale, rng):
    """13.2.6 layer_sizes = [N, U_1, ..., U_L, C].

    Returns theta = [w, w_final]: w is the list of hidden-layer weight matrices
    W_1 .. W_L and w_final the weights of the final linear combination.
    Each matrix has shape (U_k + 1, U_{k+1}); row 0 holds the biases.
    """
    weights = [scale * rng.standard_normal((U_k + 1, U_next))
               for U_k, U_next in zip(layer_sizes[:-1], layer_sizes[1:])]
    return [weights[:-1], weights[-1]]


def feature_transforms(a, w, stats=None):
    """13.2.6 Output of the last hidden layer for the points a (rows).

    stats: None for a plain network; with batch normalization (13.6) a list with
    one (mean, std) per hidden layer, used to standard normalize that layer's output.
    """
    for k, W in enumerate(w):
        a = activation(W[0] + a @ W[1:])
        if stats is not None:
            mean, std = stats[k]
            a = (a - mean) / std
    return a


def model(x, theta, stats=None):
    """13.2.6 The final linear combination of the last hidden layer's output: one score per song."""
    f = feature_transforms(x, theta[0], stats)
    return theta[1][0] + f @ theta[1][1:]


def normalization_stats(x, w):
    """13.6 Mean and std of every hidden layer's output over the points x.

    Layer by layer: each layer's output is normalized before it feeds the next one.
    """
    stats, a = [], x
    for W in w:
        a = activation(W[0] + a @ W[1:])
        mean, std = np.mean(a, axis=0), np.sqrt(np.var(a, axis=0) + EPS)
        stats.append((mean, std))
        a = (a - mean) / std
    return stats


# ========================================================================= cost

def log_softmax(scores):
    """log of the softmax of each row; subtracting the row max avoids overflow in exp."""
    scores = scores - np.max(scores, axis=1, keepdims=True)
    return scores - np.log(np.sum(np.exp(scores), axis=1, keepdims=True))


def multiclass_softmax(x, y, theta, stats=None):
    """7.5 Multi-class softmax cost (categorical cross entropy), averaged over the points."""
    return -np.mean(log_softmax(model(x, theta, stats))[np.arange(len(y)), y])


def training_cost(theta, x, y, batch_norm, weight_decay):
    """The cost minimized on one mini-batch.

    With batch_norm the layers are normalized with this batch's own mean/std (13.6),
    so the normalization is part of what autograd differentiates.
    weight_decay adds weight_decay * (sum of squared non-bias weights).
    """
    stats = normalization_stats(x, theta[0]) if batch_norm else None
    cost = multiclass_softmax(x, y, theta, stats)
    if weight_decay:
        cost = cost + weight_decay * sum(np.sum(W[1:] ** 2) for W in theta[0] + [theta[1]])
    return cost


gradient = compute_grad(training_cost)      # gradient w.r.t. theta (the first argument)


# ==================================================================== model

class MLPClassifier(Classifier):
    """Ch. 13 Fully connected network with a softmax output over the 48 songs.

    hidden:         layer widths, e.g. (128, 64); every hidden layer uses ReLU
    batch_norm:     13.6 standard normalize each hidden layer's output (after the
                    activation, as in the book). Training normalizes with the
                    mini-batch's mean/std; prediction uses the mean/std over the
                    whole training set at the kept epoch (13.6.3).
    early_stopping: 13.7 hold out `val_fraction` of the training rows and keep the
                    weights from the epoch with the best validation cost
                    (`patience` epochs without improvement -> stop)
    scale:          size of the random initial weights (network_initializer)
    Trained with mini-batch gradient descent (7.8) on the multi-class softmax cost (7.5).

    embed(X) returns the last hidden layer's activations: these are the
    LEARNED FEATURES compared against A's hand-designed ones.

    After fit: theta_, stats_ (None without batch norm), cost_history_ (training cost
    per epoch), val_cost_history_ (validation cost per epoch), best_epoch_.
    """

    def __init__(self, hidden=(128,), activation: str = "relu", batch_norm: bool = True,
                 early_stopping: bool = True, val_fraction: float = 0.1, patience: int = 10,
                 lr: float = 1e-2, epochs: int = 200, batch_size: int = 64,
                 weight_decay: float = 0.0, scale: float = 0.1, seed: int = 0):
        self.hidden, self.activation, self.batch_norm = hidden, activation, batch_norm
        self.early_stopping, self.val_fraction, self.patience = early_stopping, val_fraction, patience
        self.lr, self.epochs, self.batch_size = lr, epochs, batch_size
        self.weight_decay, self.scale, self.seed = weight_decay, scale, seed

    def fit(self, X, y):
        if self.activation != "relu":
            raise ValueError("only activation='relu' is implemented")
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=int)
        rng = np.random.default_rng(self.seed)
        self.seen_ = np.isin(np.arange(N_SONGS), y)

        # 13.7 hold out a random val_fraction of the rows for early stopping
        if self.early_stopping:
            perm = rng.permutation(len(y))
            n_val = max(1, int(self.val_fraction * len(y)))
            X_val, y_val = X[perm[:n_val]], y[perm[:n_val]]
            X, y = X[perm[n_val:]], y[perm[n_val:]]

        theta = network_initializer([X.shape[1], *self.hidden, N_SONGS], self.scale, rng)

        # 7.8 mini-batch gradient descent
        self.cost_history_, self.val_cost_history_ = [], []
        best_cost, best, waited = np.inf, None, 0
        self.best_epoch_ = self.epochs
        for epoch in range(1, self.epochs + 1):
            perm = rng.permutation(len(y))
            for start in range(0, len(y), self.batch_size):
                idx = perm[start:start + self.batch_size]
                grad_w, grad_final = gradient(theta, X[idx], y[idx], self.batch_norm, self.weight_decay)
                # each step builds new arrays, so a theta saved below is never changed afterwards
                theta = [[W - self.lr * G for W, G in zip(theta[0], grad_w)],
                         theta[1] - self.lr * grad_final]

            stats = normalization_stats(X, theta[0]) if self.batch_norm else None
            self.cost_history_.append(multiclass_softmax(X, y, theta, stats))

            if self.early_stopping:
                val_cost = multiclass_softmax(X_val, y_val, theta, stats)
                self.val_cost_history_.append(val_cost)
                if val_cost < best_cost:                 # new best: remember this epoch
                    best_cost, waited, self.best_epoch_ = val_cost, 0, epoch
                    best = (theta, stats)
                else:
                    waited += 1
                    if waited >= self.patience:
                        break

        self.theta_, self.stats_ = best if best is not None else (theta, stats)
        return self

    def predict_scores(self, X):
        """(n, d) -> (n, N_SONGS) log-probabilities; songs absent from training get -inf."""
        scores = log_softmax(model(np.asarray(X, dtype=float), self.theta_, self.stats_))
        scores[:, ~self.seen_] = -np.inf
        return scores

    def embed(self, X) -> np.ndarray:
        """(n, d) -> (n, hidden[-1]) learned features: the last hidden layer's output."""
        return feature_transforms(np.asarray(X, dtype=float), self.theta_[0], self.stats_)
