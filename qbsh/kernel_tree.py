"""Two more nonlinear classifiers for comparison with D's MLP: an RBF kernel SVM and a random forest.

Owner: B (added for the features x models table, experiments/exp_feature_model_table.py).
Course methods: support vector machines 6.5 with kernels 12 (RBF kernel 12.5);
trees, bagging and random forests 14 (and bagging / ensembling 11.9).

These wrap scikit-learn (allowed for the project per Piazza; the team's own optimizer
work is the softmax in linear.py and D's MLP). They follow contracts.Classifier, so they
drop into the same Pipeline and evaluation code as the other models.
They live in their own file so they don't touch D's nonlinear.py.
"""
from __future__ import annotations

import numpy as np

from .contracts import N_SONGS, Classifier


def _full_scores(part: np.ndarray, classes: np.ndarray, n: int) -> np.ndarray:
    """Scores for the songs seen in training -> (n, N_SONGS), unseen songs = -inf."""
    scores = np.full((n, N_SONGS), -np.inf)
    scores[:, classes] = part
    return scores


class KernelSVM(Classifier):
    """6.5 / 12.5 Multi-class SVM with an RBF kernel exp(-gamma ||x - x'||^2).

    Multi-class by one-versus-all (7.2): the score of a song is its one-versus-rest
    decision value. C is the inverse regularization strength.
    gamma="scale" means 1 / (n_features * Var(X)), i.e. 1 / n_features for standardized X.
    """

    def __init__(self, C: float = 10.0, gamma="scale"):
        self.C, self.gamma = C, gamma

    def fit(self, X, y):
        from sklearn.svm import SVC
        self.svm_ = SVC(kernel="rbf", C=self.C, gamma=self.gamma,
                        decision_function_shape="ovr").fit(X, y)
        return self

    def predict_scores(self, X):
        part = self.svm_.decision_function(X)
        if part.ndim == 1:                                  # only two songs seen in training
            part = np.column_stack([-part, part])
        return _full_scores(part, self.svm_.classes_, len(X))


class RandomForest(Classifier):
    """14 Random forest: bagged decision trees, each split on a random subset of features.

    Score of a song = fraction of trees voting for it (predict_proba).
    max_depth limits each tree's depth (None = grow until leaves are pure): the complexity knob.
    """

    def __init__(self, n_trees: int = 500, max_depth: int | None = None, max_features="sqrt",
                 seed: int = 0):
        self.n_trees, self.max_depth = n_trees, max_depth
        self.max_features, self.seed = max_features, seed

    def fit(self, X, y):
        from sklearn.ensemble import RandomForestClassifier
        self.forest_ = RandomForestClassifier(n_estimators=self.n_trees, max_depth=self.max_depth,
                                              max_features=self.max_features,
                                              random_state=self.seed, n_jobs=-1).fit(X, y)
        return self

    def predict_scores(self, X):
        return _full_scores(self.forest_.predict_proba(X), self.forest_.classes_, len(X))
