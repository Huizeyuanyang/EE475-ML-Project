"""Ensembling by majority vote (bagging / ensembling 11.9, with the trees of 14 as one voter).

Owner: B (added for the features x models table).

Each member model votes for its top-1 song; the song with the most votes wins.
Ranking metrics (top-5, top-10, MRR) need a full score row, so ties and the rest of the
ranking are broken by the members' average Borda score (each member's ranking turned into
48 - rank, scaled to [0, 1) and averaged), which is always worth less than one vote.

Members whose code is still a stub (e.g. D's MLP before PR #4 is merged) are skipped at
fit time, so the same ensemble picks up the MLP automatically once it exists.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from .contracts import N_SONGS, Classifier


def borda(scores: np.ndarray) -> np.ndarray:
    """(n, N_SONGS) scores -> (n, N_SONGS) in [0, 1): the best song gets (N-1)/N, the worst 0."""
    ranks = np.argsort(np.argsort(scores, axis=1), axis=1)      # 0 = lowest score
    return ranks / N_SONGS


class MajorityVote(Classifier):
    """Majority vote over member classifiers, each fit on the same features."""

    def __init__(self, members: Sequence[tuple[str, Callable[[], Classifier]]]):
        self.members = list(members)

    def fit(self, X, y):
        self.fitted_, self.skipped_ = [], []
        for name, make in self.members:
            try:
                self.fitted_.append((name, make().fit(X, y)))
            except NotImplementedError:
                self.skipped_.append(name)
        if not self.fitted_:
            raise NotImplementedError("ensemble: every member is still a stub")
        self.seen_ = np.isin(np.arange(N_SONGS), y)
        return self

    @property
    def voters_(self) -> list[str]:
        return [name for name, _ in self.fitted_]

    def predict_scores(self, X):
        votes = np.zeros((len(X), N_SONGS))
        tiebreak = np.zeros((len(X), N_SONGS))
        for _, model in self.fitted_:
            s = model.predict_scores(X)
            votes[np.arange(len(X)), np.argmax(s, axis=1)] += 1
            tiebreak += borda(s)
        scores = votes + tiebreak / len(self.fitted_)               # tiebreak < 1 vote
        scores[:, ~self.seen_] = -np.inf
        return scores
