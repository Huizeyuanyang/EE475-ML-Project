"""Synthetic imperfect humming, for the noise-robustness experiment (exp_noise.py).

Owner: D.

Each function takes a pitch matrix like QueryData.pitch, (n, T) semitones with np.nan for
unvoiced frames, and returns a corrupted copy of the same shape. Unvoiced frames stay NaN.
The inputs are never modified. `seed` makes the corruption reproducible.

The kinds of corruption (jitter, dropped voiced frames, tempo distortion) are the ones in
docs/experiment_plan.md. The exact definitions and strengths are for the team to decide.
"""
from __future__ import annotations

import numpy as np


def add_pitch_jitter(pitch: np.ndarray, std_semitones: float, seed: int = 0) -> np.ndarray:
    """Add independent Gaussian noise (std in semitones) to every voiced frame.

    TODO(D)
    """
    pitch = np.asarray(pitch, dtype=float)
    rng = np.random.default_rng(seed)
    return pitch + std_semitones * rng.standard_normal(pitch.shape)


def drop_voiced_frames(pitch: np.ndarray, fraction: float, seed: int = 0) -> np.ndarray:
    """Turn a random `fraction` (0..1) of each query's voiced frames into NaN.

    The frames are picked independently and uniformly from each query's voiced frames.
    The count is rounded down, so for fraction < 1 every query keeps at least one voiced frame.
    """
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"fraction must be in [0, 1], got {fraction}")
    rng = np.random.default_rng(seed)
    out = np.array(pitch, dtype=float)            # a copy: the input is never modified
    rows = out.reshape(-1, out.shape[-1])         # a view, so writing a row writes `out`
    for row in rows:
        voiced = np.flatnonzero(~np.isnan(row))
        n_drop = int(fraction * len(voiced))
        if n_drop:
            row[rng.choice(voiced, size=n_drop, replace=False)] = np.nan
    return out


def warp_tempo(pitch: np.ndarray, rate: float) -> np.ndarray:
    """Play each query `rate` times faster (rate > 1) or slower (rate < 1), keeping T frames.

    Output frame t takes the original frame nearest to time t * rate (nearest-neighbour
    resampling, so unvoiced frames stay NaN and no pitch values are invented).
      rate < 1: only the first T * rate frames of the original are stretched over all T frames.
      rate > 1: the whole query ends after about T / rate frames; the remaining frames are
                NaN, because we have no recording of what the singer would have hummed next.
    rate = 1 returns an unchanged copy.
    """
    if rate <= 0:
        raise ValueError(f"rate must be positive, got {rate}")
    pitch = np.asarray(pitch, dtype=float)
    T = pitch.shape[-1]
    src = np.round(np.arange(T) * rate).astype(int)  # original frame for each output frame
    inside = src < T
    out = np.full(pitch.shape, np.nan)
    out[..., inside] = pitch[..., src[inside]]
    return out
