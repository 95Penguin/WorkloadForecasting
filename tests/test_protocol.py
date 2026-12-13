import unittest
import numpy as np
from utils.windows import make_windows
from models.model import run
from models.selection import combine, select
from models.historical_matching import retrieve
from models.calibration import calibrate, matured, ratio


class ProtocolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.values = np.random.default_rng(3).normal(size=48*18)
        cls.split = (10,14,18)
        cls.w = make_windows(cls.values, cls.split, 48)

    def test_historical_candidates(self):
        w = self.w
        delta, spread, weights = retrieve(w,48)
        np.testing.assert_allclose(weights.sum(1),1)
        self.assertTrue((weights[0,3:] == 0).all())
        self.assertTrue((spread >= 0).all())
        self.assertTrue(np.isfinite(delta).all())
        avg = retrieve(w,48,3,'equal')[0]
        np.testing.assert_allclose(avg,(w.paths-w.levels[:,:,None]).mean(1),atol=1e-12)
        with self.assertRaises(ValueError):
            retrieve(w,12)

    def test_invariance_to_future_edits(self):
        w = self.w
        boundary = w.origins[w.test][30]
        x = self.values.copy()
        x[boundary+1:] += 200
        other = make_windows(x,self.split,48)
        p1,_ = run(w,48)
        p2,_ = run(other,48)
        for k in p1:
            np.testing.assert_allclose(p1[k][:31],p2[k][:31],err_msg=k)

    def test_delayed_updates_with_gaps(self):
        ts = np.array([0,1,2,6,7,14,17,20])
        ev = np.arange(24).reshape(8,3)
        out = matured(ts,ev,.97)
        for j,h in enumerate((1,2,3)):
            for i,t in enumerate(ts):
                ok = ts+h<=t
                expected = np.dot(ev[ok,j],.97**(t-ts[ok]-h))
                self.assertAlmostEqual(out[i,j],expected)

    def test_validation_selection_is_blind_to_test(self):
        times = np.r_[np.arange(50),np.arange(62,91)]
        b = np.zeros((len(times),12))
        y = np.ones_like(b)
        refs = {'good':y.copy(),'bad':b.copy()}
        c, before = select(times,y,b,refs,50,48)
        self.assertEqual(c,'good')
        y[50:] = -100.
        self.assertEqual((c,before),select(times,y,b,refs,50,48))

    def test_gate_limits_and_disjoint_targets(self):
        y = np.ones((100,12))
        np.testing.assert_allclose(ratio(y,y*0),.5)
        np.testing.assert_allclose(ratio(y,y*.1),1.)
        np.testing.assert_allclose(ratio(-y,y),0.)
        with self.assertRaises(ValueError):
            calibrate(np.arange(100),y,y,y,y>0,60,48)
        out = combine(np.arange(100),y,y*0,y,48)
        np.testing.assert_allclose(out[12:],1.)


if __name__ == '__main__':
    unittest.main()
