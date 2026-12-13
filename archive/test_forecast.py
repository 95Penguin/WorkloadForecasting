"""Small deterministic checks. No model training or network needed."""
import unittest

import numpy as np

from datasets import DAY, HORIZON
from forecast import make_windows, shape_weights
from matching import SCALES, feedback, fuse, match, matching_inputs, uncertainty
from run import scores


class TestForecast(unittest.TestCase):
    def setUp(self):
        self.values = np.random.default_rng(9).normal(100, 5, DAY * 7)
        self.split = (5, 6, 7)
        self.w = make_windows(self.values, self.split)

    def test_inputs_and_boundaries(self):
        w = self.w
        self.assertLess((w.origins[w.train] + HORIZON).max(), DAY * 5)
        self.assertGreaterEqual(w.origins[w.validation].min(), DAY * 5)
        self.assertLess((w.origins[w.validation] + HORIZON).max(), DAY * 6)
        self.assertGreaterEqual(w.origins[w.test].min(), DAY * 6)
        now, days = matching_inputs(w)
        np.testing.assert_allclose(now[:, :8], w.recent)
        np.testing.assert_allclose(days[:, :, :8], w.prefixes)
        np.testing.assert_allclose(match(w, now, days, 8)[0], shape_weights(w))
        for s in SCALES:
            weights, _ = match(w, now, days, s)
            np.testing.assert_allclose(weights.sum(1), 1.)

    def test_no_future_transfer(self):
        w = self.w
        i = np.flatnonzero(w.test)[30]
        changed = self.values.copy()
        changed[w.origins[i]+1:] += 10000
        other = make_windows(changed, self.split)
        self.assertFalse(np.allclose(w.target[i], other.target[i]))

        def inputs(z):
            now, days = matching_inputs(z)
            matches = [match(z, now, days, s) for s in SCALES]
            risk = uncertainty(z, matches, z.paths[:, :, -1] - z.levels)
            return [z.history[i], z.paths[i], risk[i], *[m[0][i] for m in matches]]

        for before, after in zip(inputs(w), inputs(other)):
            np.testing.assert_allclose(before, after)

    def test_adaptive_and_static(self):
        risk = np.array([0., 1., .5, .25, .75])
        args = np.zeros(5), np.ones(5), 1 - risk[:3], risk
        pred, gate = fuse(*args, adaptive=True)
        _, fixed = fuse(*args, adaptive=False)
        self.assertLess(gate["prior_validation_z_mae"], fixed["prior_validation_z_mae"])
        np.testing.assert_allclose(pred, [0.75, 0.25])
        self.assertTrue(np.all((pred >= 0) & (pred <= 1)))

    def test_zero_and_missing(self):
        self.values[-2] = 0
        self.values[5 * DAY + 3] = np.nan
        w = make_windows(self.values, self.split)
        self.assertTrue(np.isfinite(w.history).all())
        self.assertFalse(w.validation[w.origins == 5 * DAY].item())
        row = next(scores({"oracle": w.target[w.test]}, w))
        self.assertEqual(row["mae"], 0.)
        self.assertEqual(row["mape_pct"], 0.)
        self.assertLess(row["mape_n"], row["windows"] * HORIZON)

    def test_feedback_matches_online_replay_with_gaps(self):
        # Explicitly replay each forecast without exposing its future labels.
        origins = np.delete(np.arange(800), [300, 305, 350, 431, 432, 450])
        n = 320
        lead = 12
        observed = np.linspace(.1, .9, 800)
        local = np.zeros(len(origins))
        history = np.ones(len(origins))
        prior = np.linspace(.2, .8, len(origins)-n)
        _, weights = feedback(origins, observed, lead, n, local, history, prior)
        for i, t in enumerate(origins[n:]):
            due = [u+lead for u in origins[:n+i] if t-DAY < u+lead <= t]
            expected = (observed[due].sum() + DAY/2 * prior[i]) / (len(due) + DAY/2)
            self.assertAlmostEqual(expected, weights[i])


if __name__ == "__main__":
    unittest.main()
