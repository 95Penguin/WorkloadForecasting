import unittest
import numpy as np
from utils.windows import make_windows
from models.variants_v12 import candidate_grid,predict
from models.ranked_retrieval import candidates
from models.consistency import combine


class Sensitivity(unittest.TestCase):
    def setUp(self):
        self.x=np.random.default_rng(52).normal(size=48*15)
        self.w=make_windows(self.x,(8,11,15),48)

    def test_same_design(self):
        for a,b in zip(candidates(self.w,48),candidate_grid(self.w,48)):
            np.testing.assert_array_equal(a,b)
        with self.assertRaises(ValueError):
            candidate_grid(self.w,12)

    def test_grid_causality(self):
        w=self.w
        cutoff=w.origins[w.test][30]
        altered=self.x.copy()
        altered[cutoff+1:]+=500
        other=make_windows(altered,(8,11,15),48)
        for n in (3,5,7):
            for l in (4,8,16):
                a=candidate_grid(w,48,n,l)
                b=candidate_grid(other,48,n,l)
                for old,new in zip(a[:3],b[:3]):
                    np.testing.assert_allclose(old[w.origins<=cutoff],new[w.origins<=cutoff])
                np.testing.assert_allclose(a[3],b[3])
                self.assertEqual(a[1].shape[1],n)
                self.assertTrue((a[2].transpose(0,2,1,3)[~a[1]]==0).all())

    def test_maturity_and_closure(self):
        w=self.w
        active=w.validation|w.test
        cut=int(w.validation.sum())
        t=w.origins[active]
        y=w.target[active]
        b=np.repeat(w.recent[active,:1],12,1)
        paths=candidate_grid(w,48)[2][active]
        p=np.random.default_rng(73).dirichlet(np.ones(7),size=(len(t),2))
        np.testing.assert_allclose(predict(t,y,b,p,paths,12),combine(t,y,b,paths,p,48)[0])
        mutated=y.copy()
        stop=t[cut+21]
        mutated[t[:,None]+np.arange(1,13)>stop]+=999
        for variant in ('no_level','no_change','no_tilt','no_feedback','history_only','static_prior','full'):
            a=predict(t,y,b,p,paths,12,variant,cut)
            c=predict(t,mutated,b,p,paths,12,variant,cut)
            ix=t<=stop if variant!='no_feedback' else t>=0
            np.testing.assert_allclose(a[ix],c[ix])
            self.assertTrue(np.isfinite(a).all())
