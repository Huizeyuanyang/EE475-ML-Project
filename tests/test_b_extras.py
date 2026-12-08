"""Contract checks for B's added comparison models (kernel_tree.py, ensemble.py). No corpus needed."""
import numpy as np
import pytest

from qbsh.baselines import NearestCentroid
from qbsh.contracts import N_SONGS

from test_contracts import accuracy, blobs, check_scores


@pytest.mark.parametrize("name", ["svm", "forest"])
def test_B_kernel_tree_models(name):
    pytest.importorskip("sklearn")
    from qbsh.kernel_tree import KernelSVM, RandomForest
    X, y = blobs()
    model = KernelSVM() if name == "svm" else RandomForest(n_trees=50)
    scores = model.fit(X, y).predict_scores(X)
    check_scores(scores, len(y))
    assert np.isneginf(scores[:, 3:]).all()          # songs unseen in training never outrank seen ones
    assert accuracy(model, X, y) >= 0.95


def test_B_majority_vote_skips_stub_members():
    from qbsh.contracts import Classifier
    from qbsh.ensemble import MajorityVote

    class Stub(Classifier):
        def fit(self, X, y):
            raise NotImplementedError("stub")

    X, y = blobs()
    vote = MajorityVote([("nc", NearestCentroid), ("stub", Stub), ("nc2", NearestCentroid)]).fit(X, y)
    assert vote.voters_ == ["nc", "nc2"] and vote.skipped_ == ["stub"]
    scores = vote.predict_scores(X)
    assert scores.shape == (len(y), N_SONGS) and not np.isnan(scores).any()
    assert accuracy(vote, X, y) >= 0.95
