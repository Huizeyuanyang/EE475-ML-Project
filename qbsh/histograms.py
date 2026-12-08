"""Histogram features (moved out of features.py so A and C don't share a file).

Owner: C (helping A).
Course method: histogram features 9.2.

A's HandDesignedFeatures imports both functions from here.
Input is the pitch matrix (n, T) in semitones with np.nan for unvoiced frames.
"""
from __future__ import annotations

import numpy as np


def pitch_histogram(pitch: np.ndarray, n_bins: int = 25, value_range=(-12.0, 12.0)) -> np.ndarray:
    """9.2 Histogram of voiced pitch values per query, normalized to sum to 1.

    Meant for key-normalized pitch, so the default range is +-1 octave around 0.
    Values outside value_range go into the edge bins, so every row sums to 1.
    pitch (n, T) with NaN -> (n, n_bins). NaN frames are ignored.

    With the defaults the bins are 24/25 semitone wide, centred near whole semitones.
    A query with no voiced frame gets a uniform row (no information, still sums to 1).
    """
    pitch = np.atleast_2d(np.asarray(pitch, dtype=float))
    lo, hi = value_range
    edges = np.linspace(lo, hi, n_bins + 1)
    voiced = ~np.isnan(pitch)
    # Clip into [lo, hi] so out-of-range values land in the edge bins.
    clipped = np.clip(np.where(voiced, pitch, lo), lo, hi)
    # Bin index 0..n_bins-1 (the right edge `hi` belongs to the last bin).
    idx = np.clip(np.searchsorted(edges, clipped, side="right") - 1, 0, n_bins - 1)
    out = np.zeros((pitch.shape[0], n_bins))
    rows = np.broadcast_to(np.arange(pitch.shape[0])[:, None], pitch.shape)
    np.add.at(out, (rows[voiced], idx[voiced]), 1.0)
    counts = out.sum(axis=1, keepdims=True)
    return np.where(counts > 0, out / np.maximum(counts, 1), 1.0 / n_bins)


def _note_intervals(row: np.ndarray) -> np.ndarray:
    """Pitch changes between consecutive notes of one query, in whole semitones.

    Walks over the voiced frames in order. A change inside one voiced stretch counts
    only when it is at least half a semitone (rounded change != 0), so a held note
    adds nothing. Across an unvoiced gap every change counts, including 0, because
    the singer started a new note (a repeated note after a breath).
    Differences of the pitch values are taken before rounding, so the result does not
    depend on the key (adding any constant to the query gives the same intervals).
    """
    voiced = np.flatnonzero(~np.isnan(row))
    if len(voiced) < 2:
        return np.empty(0)
    diffs = np.rint(np.diff(row[voiced]))
    after_gap = np.diff(voiced) > 1
    return diffs[(diffs != 0) | after_gap]


def interval_histogram(pitch: np.ndarray, max_interval: int = 12) -> np.ndarray:
    """9.2 Histogram of pitch changes between consecutive voiced frames (or notes).

    Key-invariant by construction: adding k semitones to a query doesn't change it.
    Round intervals to whole semitones, clip to [-max_interval, max_interval].
    pitch (n, T) with NaN -> (n, 2 * max_interval + 1), each row sums to 1.

    Column j is the interval j - max_interval (so the middle column is "same note").
    Intervals are counted between notes, not frames (see _note_intervals); counting
    every frame would put almost all the mass on 0 because notes are held.
    A query with fewer than two notes gets all its mass on 0.
    """
    pitch = np.atleast_2d(np.asarray(pitch, dtype=float))
    n_bins = 2 * max_interval + 1
    out = np.zeros((pitch.shape[0], n_bins))
    for i, row in enumerate(pitch):
        iv = _note_intervals(row)
        if len(iv) == 0:
            out[i, max_interval] = 1.0
            continue
        cols = (np.clip(iv, -max_interval, max_interval) + max_interval).astype(int)
        np.add.at(out[i], cols, 1.0)
        out[i] /= len(iv)
    return out
