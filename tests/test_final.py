import unittest
import numpy as np
from models.final import replay
from models.guard_v16 import variants


class FinalForecastTests(unittest.TestCase):
    def setUp(self):
        self.t = np.r_[np.arange(30), np.arange(45, 80)]
        self.y = np.random.default_rng(14).normal(size=(len(self.t),12))
        self.a = np.zeros_like(self.y)
        self.b = np.ones_like(self.y)

    def test_cold_start_and_bounds(self):
        for q in variants(self.t,self.y,self.a,self.b,48,.8).values():
            np.testing.assert_array_equal(q[0],self.a[0])
            self.assertTrue(((q>=0)&(q<=1)).all())
        tied = variants(self.t,self.y,self.b,self.b,48,.8)
        np.testing.assert_array_equal(tied['v16'],self.b)

    def test_separate_directions(self):
        single = self.b.copy()
        single[-1] = -1
        q = variants(self.t,self.b,self.a,single,48,.8)
        np.testing.assert_array_equal(q['v16'][-1],0)
        self.assertTrue((q['no_direction'][-1]<0).all())

    def test_large_errors_reduce_updates(self):
        q = variants(self.t,100*self.b,self.a,self.b,48,.8)
        self.assertLess(q['v16'][-1,0],.001)
        self.assertEqual(q['no_shrink'][-1,0],1.)

    def test_end_to_end_delayed_labels(self):
        rng = np.random.default_rng(11)
        paths = rng.normal(size=(len(self.t),2,7,12))
        weights = np.full(paths.shape[:3],1/7)
        for cold in [True,False]:
            def run(y):
                return replay(self.t,y,self.a,paths,weights,48,30,.8,cold)
            out,_,choice = run(self.y)
            for i in (30,35,55):
                y = self.y.copy()
                y[self.t[:,None]+np.arange(1,13)>self.t[i]] += 50.
                altered,_,readout = run(y)
                self.assertEqual(choice,readout)
                np.testing.assert_array_equal(altered[:i-29],out[:i-29])
        with self.assertRaises(ValueError):
            replay(self.t,self.y,self.a,paths,weights,48,5,.8)
