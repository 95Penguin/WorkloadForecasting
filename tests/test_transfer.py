import unittest
import numpy as np
from models.transfer import weights, predict, historical
from utils.windows import make_windows
from experiments.tree import features


class TransferTest(unittest.TestCase):
    def test_exact_convex_solution(self):
        # Independent direct residual check at irregular timestamps across all faces.
        rng=np.random.default_rng(15)
        times=np.delete(np.arange(100),[5,12,13,20,23])
        x,y,z,t=rng.normal(size=(4,len(times),3))
        a,b=weights(times,t,x,y,z,.93)
        self.assertTrue(((a>=0)&(b>=0)&(a+b<=1+1e-10)).all())
        for i in (3,9,35,56,89):
            for h in range(3):
                due=times+h+1
                keep=due<=times[i]
                discount=.93**(times[i]-due[keep])
                def cost(u,v):
                    err=(1-u-v)*x[keep,h]+u*y[keep,h]+v*z[keep,h]-t[keep,h]
                    return discount@(err*err)
                self.assertLessEqual(cost(a[i,h],b[i,h]),min(cost(k/10,l/10)
                    for k in range(11) for l in range(11-k))+1e-8)

    def test_identical_references(self):
        x=np.arange(50)[:,None].astype(float)
        u,v=weights(np.arange(50),.3*x,0*x,x,x,.95)
        np.testing.assert_allclose((u+v)[2:],.3)

    def test_unseen_future(self):
        rng=np.random.default_rng(11)
        x=rng.normal(size=48*16)
        w=make_windows(x,(9,12,16),48)
        at=w.origins[w.test][24]
        x[at+1:]=rng.normal(100,15,len(x)-at-1)
        other=make_windows(x,(9,12,16),48)
        p1,g1=predict(w,48,True)
        p2,g2=predict(other,48,True)
        np.testing.assert_allclose(g1[:25],g2[:25])
        for name in p1:
            np.testing.assert_allclose(p1[name][:25],p2[name][:25])
        for (a,_),(b,_) in zip(features(w,48),features(other,48)):
            np.testing.assert_allclose(a[w.test][:25],b[other.test][:25])

    def test_same_day_means(self):
        w=make_windows(np.random.default_rng(1).normal(size=48*16),(9,12,16),48)
        raw,aligned=historical(w,48,3,'equal')
        np.testing.assert_allclose(raw,w.paths.mean(1),atol=1e-10)
        np.testing.assert_allclose(aligned,raw+w.recent[:,:3].mean(1,keepdims=True)-
                                   w.levels.mean(1,keepdims=True),atol=1e-10)
