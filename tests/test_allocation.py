import unittest

import numpy as np
from allocation import Posterior, evaluate, fit, simplex
from run import experiment
from scenario import BUDGET, INCUMBENT, NOISE, RESPONSE, WEEKS, simulate


class BudgetTests(unittest.TestCase):
    def test_grid_is_complete(self):
        plans = simplex(5, 20)
        self.assertEqual(len(plans), 10626)
        self.assertEqual(len(np.unique(plans, axis=0)), len(plans))
        self.assertGreaterEqual(plans.min(), 0)
        np.testing.assert_allclose(plans.sum(axis=1), 1)
        np.testing.assert_allclose(plans * 20, np.rint(plans * 20))

    def test_fast_planning_matches_full_replay(self):
        spend, _, _ = simulate(6)
        np.testing.assert_allclose(RESPONSE.weights().sum(0), 1)
        plans = simplex(5, 4)[::9] * BUDGET
        for history in (spend, spend[:2], spend[:0]):
            actual = RESPONSE.future(history, plans, WEEKS)
            for i, plan in enumerate(plans):
                replay = np.vstack([history, np.tile(plan, (WEEKS, 1))])
                expected = RESPONSE.design(replay)[-WEEKS:].sum(0)
                np.testing.assert_allclose(actual[i], expected)

    def test_shared_baseline_cancels(self):
        spend, y, _ = simulate(1)
        post = fit(RESPONSE.design(spend), y, NOISE)
        _, scores = evaluate(RESPONSE, post, spend, INCUMBENT[None, :], INCUMBENT, BUDGET, WEEKS)
        np.testing.assert_allclose(scores, 0, atol=1e-10)

    def test_correlated_effects(self):
        post = Posterior(np.array([2, 1]), np.array([[4, 1], [1, 3]]))
        mean, sd, lower = post.differences(np.array([[1, -1]]))
        self.assertAlmostEqual(mean.item(), 1)
        self.assertAlmostEqual(sd.item() ** 2, 5)
        self.assertLess(lower.item(), mean.item())

    def test_invalid_budget(self):
        spend, y, _ = simulate(1)
        post = fit(RESPONSE.design(spend), y, NOISE)
        with self.assertRaises(ValueError):
            evaluate(RESPONSE, post, spend, np.ones((1, 5)), INCUMBENT, BUDGET, WEEKS)

    def test_decisions_obey_objectives(self):
        plans = experiment(42)[0]["plans"]
        self.assertEqual(plans["Oracle"]["regret"], 0)
        for row in plans.values():
            self.assertLessEqual(row["estimated_gain"], plans["Mean"]["estimated_gain"])
            self.assertLessEqual(row["gain_p10"], plans["P10"]["gain_p10"])
            self.assertGreaterEqual(row["regret"], 0)

    def test_limit_is_total_turnover(self):
        for seed in range(41, 46):
            plans = experiment(seed)[0]["plans"]
            plan = plans["P10 limited"]
            shares = np.array(list(plan["shares"].values()))
            moved = np.maximum(shares - INCUMBENT, 0).sum()
            self.assertAlmostEqual(moved, plan["budget_moved"])
            self.assertLessEqual(moved, 0.10 + 1e-12)
            self.assertGreaterEqual(plan["gain_p10"], -1e-10)
