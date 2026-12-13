import unittest
import numpy as np
import torch
from experiments.probe_v8 import oracle
from models.horizon_v8 import HorizonRanker,readout
from models.consistency import combine
from models.reliability_v9 import evaluate


class HorizonTests(unittest.TestCase):
    def test_groups_and_mask(self):
        torch.set_num_threads(1)
        valid=torch.tensor([[True,True,False],[True,False,False]])
        paths=torch.randn(2,2,3,12)
        for mode,params in [('blocks',108),('smooth',110)]:
            net=HorizonRanker(mode)
            self.assertEqual(sum(p.numel() for p in net.parameters()),params)
            p=net(torch.randn(2,3,5),valid)
            torch.testing.assert_close(p.sum(2),torch.ones_like(p[:,:,0]))
            self.assertTrue((p[:,:,2]==0).all())
            expanded=p.repeat_interleave(12//p.shape[-1],dim=-1)
            expected=(paths*expanded).sum(2)
            torch.testing.assert_close(readout(p,paths),expected)
            torch.testing.assert_close(expected[1],paths[1,:,0])

    def test_oracle_ties(self):
        paths=np.ones((2,3,12))
        paths[0,0,:4]=0
        paths[0,1,4:]=0
        paths[:,2,:]=0
        stats=oracle(paths,np.array([[1,1,0],[1,1,1]],bool),np.zeros((2,12)))
        self.assertEqual(stats['switch'],.5)
        self.assertEqual(stats['oracle_split'],0)


class ReliabilityTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(317)
        self.t=np.r_[0:60,70:200]
        n=len(self.t)
        self.y,self.b=rng.normal(size=(2,n,12))
        self.paths=rng.normal(size=(n,2,7,12))
        self.x=rng.uniform(size=(n,7,5))
        self.p=rng.dirichlet(np.ones(7),size=(n,2))

    def test_invariance_to_future_truth(self):
        cut=90
        stop=125
        later=self.y.copy()
        later[self.t[:,None]+np.arange(1,13)>self.t[stop]]+=100.
        p=np.repeat(self.p[...,None],12,axis=-1)
        def replay(y):
            return evaluate(self.t,y,self.b,p,self.paths,self.x,48,cut)[0]
        a,b=replay(self.y),replay(later)
        for name in a:
            np.testing.assert_allclose(a[name][:stop-cut+1],b[name][:stop-cut+1],atol=1e-10)
        pred,w=combine(self.t,self.y,self.b,self.paths,self.p,48)
        np.testing.assert_allclose(pred[cut:],a['fixed'],atol=1e-10)
        np.testing.assert_allclose(w.sum(2),1.)
        self.assertTrue((w>=0).all())
        np.testing.assert_allclose(w[0],np.tile([.5,0.,.5],(12,1)))

    def test_constant_series_and_invalid_mass(self):
        p=self.p.copy()
        for day in (48,288):
            pred,w=combine(self.t,self.y*0,self.b*0,self.paths*0,p,day)
            self.assertTrue(np.isfinite(w).all())
            np.testing.assert_allclose(pred,0.)
        with self.assertRaises(ValueError):
            combine(self.t,self.y,self.b,self.paths,p*0,48)
