import unittest
import numpy as np

from adaptive import align, candidates, rolling_stats, external
from datasets import DAY, HORIZON as H, Series, check_files
from forecast import make_windows
from evaluate_v2 import evaluate, summarize
from fallback_v2 import route


class TestValidation(unittest.TestCase):
    def test_external_snapshot(self):
        check_files()
        items = list(external())
        self.assertEqual(len(items),20)
        for s in items:
            self.assertTrue(np.isfinite(s.values).all())
            self.assertEqual(len(s.values),4800)

    def test_route_only_uses_matured_errors(self):
        t = np.delete(np.arange(200),[70,81,120])
        rng = np.random.default_rng(77)
        truth = rng.normal(size=200)
        experts = rng.normal(size=(len(t),H,5))
        n = 90
        pred,g = route(t,truth,experts,n,48)
        future = truth.copy()
        future[t[n+32]+1:] += 100
        pred2,_ = route(t,future,experts,n,48)
        np.testing.assert_allclose(pred[:33],pred2[:33])
        np.testing.assert_allclose(g.sum(2),1.)
        _,frozen = route(t,truth,experts,n,48,True)
        np.testing.assert_allclose(frozen,np.broadcast_to(frozen[0],frozen.shape))

    def test_disjoint_services(self):
        development = {s.name for s in external()}
        holdout = {s.name for s in external(True)}
        self.assertEqual(len(holdout),30)
        self.assertFalse(development & holdout)

    def test_matured_errors(self):
        # Compare vectorised feedback against slow per-lead replay, with gaps.
        t = np.delete(np.arange(3,100),[7,8,20,21,30,50,66])
        rng = np.random.default_rng(1)
        obs = rng.normal(size=100)
        a,b = rng.normal(size=(2,len(t),H))
        stats = rolling_stats(t,obs,a,b,DAY,2.)
        decay = .5**(1/24)
        for h in range(H):
            due = t+h+1
            for i in range(0,len(t),9):
                use = due<=t[i]
                err = obs[due[use]]-a[use,h]
                delta = b[use,h]-a[use,h]
                coeff = (1-decay)*decay**(t[i]-due[use])
                check = [coeff@v for v in (err*delta,delta**2,abs(err),abs(err-delta))]
                np.testing.assert_allclose(stats[i,h],check,atol=1e-10)

    def test_search_finds_shift(self):
        x = np.random.default_rng(21).normal(10,1,8*DAY)
        t = 7*DAY+20
        for day in range(1,4):
            end = t-day*DAY+3
            x[end-23:end+1] = x[t-23:t+1] + day
        w = make_windows(x,(6,7,8))
        _, shifts = align(w,DAY,6)
        np.testing.assert_array_equal(shifts[w.origins==t,2,:],np.full((1,3),3))

    def test_all_arms_ignore_unobserved_targets(self):
        # Re-run every candidate after replacing all future observations.
        x = np.random.default_rng(9).normal(10,2,48*14)
        split = (8,10,14)
        w = make_windows(x,split,48)
        t = w.origins[w.test][19]
        original = candidates(w,48)[0]
        x[t+1:] += 100.
        other = candidates(make_windows(x,split,48),48)[0]
        for arm in original:
            np.testing.assert_allclose(original[arm][:20],other[arm][:20],atol=1e-8,err_msg=arm)

    def test_metrics(self):
        x = np.arange(48*14,dtype=float)
        s = Series('toy','s',None,x,((8,10,14),))
        w = make_windows(x,s.splits[0],48)
        rows = list(evaluate(w,s,s.splits[0],48)(w.target[w.test]-1/w.scale))
        self.assertAlmostEqual(rows[0]['mase'],1/48)
        self.assertAlmostEqual(rows[0]['mae'],1.)
        high = rows[1]
        self.assertEqual(high['points'],high['windows']*H)
        self.assertAlmostEqual(high['under_pct'],high['wape_pct'])
        repeat = [dict(dataset='d',model='m',seed=i,**rows[0]) for i in range(3)]
        summary = next(summarize(repeat))
        self.assertEqual(summary['windows'],w.test.sum())
        self.assertAlmostEqual(summary['z_mae_sd'],0.)


if __name__=='__main__':
    unittest.main()
