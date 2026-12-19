"""Finite-lag response model and exact search over a budget simplex."""

from dataclasses import dataclass
from itertools import combinations
from statistics import NormalDist

import numpy as np


def simplex(channels, units):
    """Integer compositions of units, divided by units to conserve spend."""
    if channels < 2 or units < 1:
        raise ValueError("Need at least two channels and one unit")
    stops = combinations(range(1, units + channels), channels - 1)
    cuts = np.array(list(stops))
    return (np.diff(cuts, axis=1, prepend=0, append=units + channels) - 1) / units


@dataclass(frozen=True)
class Response:
    retention: np.ndarray
    scale: np.ndarray
    memory: int = 8

    def __post_init__(self):
        if self.memory < 1 or self.retention.shape != self.scale.shape:
            raise ValueError("Invalid memory or channel dimensions")
        if np.any((self.retention < 0) | (self.retention >= 1)) or np.any(self.scale <= 0):
            raise ValueError("Require 0 <= retention < 1 and positive scales")

    def weights(self):
        w = self.retention[None, :] ** np.arange(self.memory)[:, None]
        return w / w.sum(axis=0)

    def design(self, spend):
        """Weekly effects. Weeks before the supplied history have zero spend."""
        x = np.asarray(spend, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(self.scale) or np.any(x < 0):
            raise ValueError("Expected a nonnegative week x channel array")
        stock = np.zeros_like(x)
        for lag, weights in enumerate(self.weights()[: len(x)]):
            stock[lag:] += x[: len(x) - lag] * weights
        return -np.expm1(-stock / self.scale)

    def future(self, history, plans, weeks):
        """Sum future effects for constant weekly allocations, preserving carryover."""
        if weeks < 1 or np.any(plans < 0) or plans.ndim != 2:
            raise ValueError("Expected a positive horizon and nonnegative plans")
        weights = self.weights()
        totals = np.zeros_like(plans, dtype=float)
        for t in range(weeks):
            # Lags <= t refer to the proposed allocation. Others come from history.
            stock = plans * weights[: t + 1].sum(axis=0)
            for lag in range(t + 1, min(self.memory, t + 1 + len(history))):
                stock += weights[lag] * history[t - lag]
            totals -= np.expm1(-stock / self.scale)
        return totals


@dataclass(frozen=True)
class Posterior:
    mean: np.ndarray
    cov: np.ndarray

    def differences(self, contrasts, quantile=0.1):
        """Posterior of differences in expected response, excluding observation noise."""
        if not 0 < quantile < 0.5:
            raise ValueError("Choose a lower quantile between zero and one half")
        mean = contrasts @ self.mean
        var = np.einsum("ij,ij->i", contrasts @ self.cov, contrasts)
        sd = np.sqrt(np.maximum(0, var))
        return mean, sd, mean + NormalDist().inv_cdf(quantile) * sd


def fit(design, y, noise, prior_mean=35.0, prior_sd=25.0):
    """Gaussian regression on channel effects, with a flat prior on the intercept."""
    if noise <= 0 or prior_sd <= 0:
        raise ValueError("Positive standard deviations required")
    # Centering integrates out the shared intercept under a flat prior.
    x = design - design.mean(axis=0)
    k = x.shape[1]
    precision = x.T @ x / noise**2 + np.eye(k) / prior_sd**2
    rhs = x.T @ (y - y.mean()) / noise**2 + np.full(k, prior_mean) / prior_sd**2
    return Posterior(np.linalg.solve(precision, rhs), np.linalg.solve(precision, np.eye(k)))


def evaluate(response, posterior, history, shares, incumbent, weekly_budget, weeks):
    """Compare every plan with the incumbent under the *same* unknown coefficients."""
    if (
        weekly_budget <= 0
        or np.any(shares < 0)
        or np.any(incumbent < 0)
        or not np.allclose(shares.sum(1), 1)
        or not np.isclose(incumbent.sum(), 1)
    ):
        raise ValueError("Budget must be positive and each allocation must sum to one")
    combined = np.vstack((shares, incumbent))
    total = response.future(history, combined * weekly_budget, weeks)
    contrasts = total[:-1] - total[-1]
    return contrasts, posterior.differences(contrasts)
