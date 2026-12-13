import unittest

from mechanisms_v3 import day_signal,loss_tensor,mixture,replay
from forecast import make_windows
from datasets import DAY,HORIZON
import numpy as np


class TestStudy(unittest.TestCase):
    def test_discounted_feedback(self):
        rng=np.random.default_rng(11)
        origins=np.delete(np.arange(130),[22,37,38])
        experts=rng.normal(size=(len(origins),12,5))
        x=rng.normal(size=130)
        a=loss_tensor(origins,x,experts,25,DAY,6)
        for i in (0,12,35,99):
            for j in (0,4,11):
                t=origins[25+i]
                due=origins+j+1
                idx=due<=t
                diff=abs(experts[idx,j]-x[due[idx],None])
                expect=(diff*.5**((t-due[idx,None])/72)).sum(0)
                np.testing.assert_allclose(a[i,j],expect)
        for group in (1,2,3,6,12):
            pred,weights=mixture(experts[25:],a,group)
            np.testing.assert_allclose(weights.sum(2),1.)
            self.assertTrue(np.all(pred<=experts[25:].max(2)+1e-9))

    def test_no_future_update(self):
        rng=np.random.default_rng(8)
        x=rng.normal(size=DAY*10)
        w=make_windows(x,(6,8,10))
        cut=w.validation.sum()-w.validation.sum()//2
        experts=rng.normal(size=(cut+w.test.sum(),12,5))
        pre=replay(w,DAY,experts)
        t=w.origins[w.test][44]
        x[t+1:]+=500
        experts[cut+45:]+=200
        post=replay(make_windows(x,(6,8,10)),DAY,experts)
        for k,v in pre.items():
            if k!='hedge_eta':
                np.testing.assert_allclose(v[:45],post[k][:45],err_msg=k)

    def test_weekly_inputs(self):
        x=np.random.default_rng(3).normal(size=DAY*13)
        w=make_windows(x,(9,11,13))
        w.train &= w.origins>=DAY*7+23
        i=np.flatnonzero(w.test)[0]
        t=w.origins[i]
        prev=t-7*DAY
        expected=w.filled[prev+1:prev+13]-w.filled[prev-2:prev+1].mean()
        expected-=(w.paths[i]-w.levels[i,:,None]).mean(0)
        for a in day_signal(w,DAY,7,lags=[7]):
            np.testing.assert_allclose(a[0][i],expected)
        with self.assertRaises(ValueError):
            day_signal(w,DAY,7,lags=[0])


if __name__=='__main__':
    unittest.main()
