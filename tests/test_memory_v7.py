import unittest
import numpy as np
from models.transfer import weights
from models.memory_v7 import compare,variable,signals


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.t=np.r_[0:140,154:320]
        self.series=np.random.default_rng(65).normal(size=(4,len(self.t),12))
        self.cut=140

    def test_constant_rate_matches_frozen_runner(self):
        y,b,f,a=self.series
        for day,hours in [(48,1),(288,6),(48,24)]:
            u,v=weights(self.t,y,b,f,a,.5**(24/(day*hours)))
            expected=b+u*(f-b)+v*(a-b)
            actual=variable(self.t,y,b,f,a,day,np.full_like(y,1/hours))
            np.testing.assert_allclose(actual,expected,rtol=1e-6,atol=1e-7)

    def test_dynamic_weights_use_matured_targets_only(self):
        y,b,f,a=self.series
        stop=self.t[self.cut+30]
        altered=y.copy()
        altered[self.t[:,None]+np.arange(1,13)>stop]+=500.
        p,best,eta,c=compare(self.t,y,b,f,a,48,self.cut)
        q,choice,rate,d=compare(self.t,altered,b,f,a,48,self.cut)
        self.assertEqual((best,eta),(choice,rate))
        np.testing.assert_allclose(c,d)
        for name in p:
            np.testing.assert_allclose(p[name][:31],q[name][:31],atol=1e-8,err_msg=name)

    def test_no_error(self):
        x=np.ones_like(self.series[0])
        a,b,c,d=compare(self.t,x,x,x,x,48,self.cut)
        for pred in a.values():
            np.testing.assert_allclose(pred,1.)
        self.assertTrue(np.isfinite(signals(self.t,x,x,x,48)).all())
