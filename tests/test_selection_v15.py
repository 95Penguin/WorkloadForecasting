import unittest
import numpy as np
from models.selection_v15 import predictions
from experiments.selection_probe import combine


class StrategyTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(615)
        self.t=np.r_[np.arange(20),np.arange(22,60)]
        self.a,self.b,self.y=rng.normal(size=(3,len(self.t),12))
        self.s=rng.uniform(-1,1,size=self.a.shape)

    def run_gate(self,y):
        return predictions(self.t,y,self.a,self.b,48,self.s,1.)

    def test_causal(self):
        reference=self.run_gate(self.y)
        for i in [0,1,8,20,43]:
            changed=self.y.copy()
            changed[self.t[:,None]+np.arange(1,13)>self.t[i]]+=100.
            for name,q in self.run_gate(changed).items():
                np.testing.assert_array_equal(q[:i+1],reference[name][:i+1])

    def test_probe_and_bounds(self):
        r=self.run_gate(self.y)
        np.testing.assert_allclose(r['B'],combine(self.t,self.y,self.a,self.b,48),atol=1e-12)
        for q in r.values():
            self.assertTrue((q>=np.minimum(self.a,self.b)-1e-12).all())
            self.assertTrue((q<=np.maximum(self.a,self.b)+1e-12).all())
        self.assertTrue((r['D']>=r['C']).all())

    def test_winner_and_ties(self):
        r=self.run_gate(self.a)
        np.testing.assert_allclose(r['B'][0],r['A'][0])
        np.testing.assert_allclose(r['B'][-1],self.a[-1],atol=1e-8)
        np.testing.assert_allclose(self.run_gate(self.b)['B'][-1],self.b[-1],atol=1e-8)
        for q in predictions(self.t,self.y,self.a,self.a,48,self.s,1.).values():
            np.testing.assert_array_equal(q,self.a)
