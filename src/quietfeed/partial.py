"""Partial drops: a sliding 1-hour volume test and a per-collector share test."""

from __future__ import annotations

import numpy as np
from scipy import stats

from .nbmodel import match_dispersion, nb_cdf
from .timeline import BUCKETS_PER_HOUR

WINDOW = BUCKETS_PER_HOUR
TAIL_ALPHA = 1e-6
RATIO_MAX = 0.6


def window_sums(x: np.ndarray, window: int = WINDOW) -> np.ndarray:
    """Sum of the `window` buckets ending at each bucket (NaN for the first window-1)."""
    out = np.full(len(x), np.nan)
    cs = np.concatenate([[0.0], np.cumsum(x, dtype=float)])
    out[window - 1 :] = cs[window:] - cs[:-window]
    return out


def volume_drop(
    counts: np.ndarray,
    mu: np.ndarray,
    r: float,
    window: int = WINDOW,
    alpha: float = TAIL_ALPHA,
    ratio_max: float = RATIO_MAX,
) -> tuple[np.ndarray, np.ndarray]:
    """Fire where the window sum is in the moment-matched NB lower tail (< alpha) and below
    `ratio_max` of its expectation. Returns (fire, observed/expected) per bucket.
    """
    obs = window_sums(counts, window)
    mean = window_sums(mu, window)
    var = window_sums(mu + mu**2 / r, window)
    fire = np.zeros(len(counts), dtype=bool)
    ratio = np.full(len(counts), np.nan)
    ok = np.isfinite(mean) & (mean > 0) & (var > mean)
    ratio[ok] = obs[ok] / mean[ok]
    r_eff = match_dispersion(mean[ok], var[ok])
    tail = nb_cdf(obs[ok], mean[ok], r_eff)
    fire[ok] = (tail < alpha) & (obs[ok] < ratio_max * mean[ok])
    return fire, ratio


def collector_drop(
    collectors: np.ndarray,
    shares: tuple[float, ...],
    window: int = WINDOW,
    alpha: float = TAIL_ALPHA,
) -> np.ndarray:
    """Per collector, fire where its window count is in the binomial lower tail (< alpha) of
    its trained share of the window total. Returns a (collectors, T) boolean array.
    """
    total = window_sums(collectors.sum(axis=0), window)
    fire = np.zeros(collectors.shape, dtype=bool)
    valid = np.isfinite(total) & (total > 0)
    for k, share in enumerate(shares):
        own = window_sums(collectors[k], window)
        tail = stats.binom.cdf(own[valid], total[valid], share)
        fire[k, valid] = tail < alpha
    return fire
