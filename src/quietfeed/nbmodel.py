"""Negative-binomial helpers. A count has mean mu and variance mu + mu^2 / r."""

from __future__ import annotations

import numpy as np
from scipy import stats

R_MIN = 0.5
R_MAX = 1000.0


def log_p0(mu: np.ndarray | float, r: float) -> np.ndarray:
    """log P(0 events) = r * log(r / (r + mu)); zero when the mean is zero."""
    mu = np.asarray(mu, dtype=float)
    return r * np.log(r / (r + mu))


def q25(mu: np.ndarray, r: float) -> np.ndarray:
    """25th-percentile count of NB(mean mu, dispersion r), elementwise."""
    mu = np.asarray(mu, dtype=float)
    return stats.nbinom.ppf(0.25, r, r / (r + mu)).astype(np.int64)


def match_dispersion(mean: np.ndarray, var: np.ndarray) -> np.ndarray:
    """Dispersion r' of the NB with the given mean and variance (needs var > mean)."""
    return mean**2 / (var - mean)


def nb_cdf(k: np.ndarray, mean: np.ndarray, r: np.ndarray) -> np.ndarray:
    """P(X <= k) for NB with the given mean and dispersion."""
    return stats.nbinom.cdf(k, r, r / (r + mean))
