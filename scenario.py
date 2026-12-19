"""Synthetic data generator. True channel coefficients are for evaluation only."""

import numpy as np
from allocation import Response

CHANNELS = ("Search", "Video", "Social", "Display", "Audio")
INCUMBENT = np.array([0.40, 0.20, 0.15, 0.15, 0.10])
RESPONSE = Response(
    retention=np.array([0.12, 0.76, 0.37, 0.48, 0.66]),
    scale=np.array([24.0, 29.0, 21.0, 18.0, 15.0]),
)
BUDGET = 100.0
WEEKS = 13
NOISE = 6.0


def simulate(seed, periods=104):
    rng = np.random.default_rng(seed)
    shares = rng.dirichlet(38 * INCUMBENT, size=periods)
    spend = shares * rng.uniform(80, 120, size=(periods, 1))
    truth = np.array([46.0, 52.0, 42.0, 21.0, 14.0])
    y = 160 + RESPONSE.design(spend) @ truth + rng.normal(0, NOISE, periods)
    return spend, y, truth
