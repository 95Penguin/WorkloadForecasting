import unittest
import numpy as np
from models.audit_v10 import bank, dates, distances, dtw, mass, feedback, strata
from models.consistency import combine


class TestAudit(unittest.TestCase):
    def test_same_phase_and_complete_responses(self):
        t=np.arange(301,585)
        end=dates(t,48,288)
        self.assertTrue(((t[:,None]-end)%48==0).all())
        self.assertLess((end+12).max(),288)
        self.assertTrue(((end[:,0]+48+12)>=288).all())
        self.assertTrue((dates(t,48)+12<=t[:,None]).all())
        with self.assertRaises(ValueError):
            dates(t,12)

    def test_frozen_bank_excludes_post_train_values(self):
        x=np.arange(900,dtype=float)
        y=x.copy()
        y[288:]+=25
        t=np.array([500,576])
        *_,a=bank(x,t,48,np.ones(5),288)
        *_,b=bank(y,t,48,np.ones(5),288)
        np.testing.assert_equal(a[:,0],b[:,0])
        # Same historical changes, aligned to the two different query levels.
        mask=dates(t,48,288)>=7
        np.testing.assert_equal((b[:,1]-a[:,1])[mask],25)

    def test_distance_and_ties(self):
        x=np.array([[[1.,2.,3.]]])
        y=np.array([[[1.,2.,3.],[1.,1.,2.],[3.,2.,1.]]])
        np.testing.assert_equal(dtw(x,y),[[0.,1.,4.]])
        d=distances(x,y)
        np.testing.assert_allclose(d['pearson'][:,[0,2]],[[0.,2.]],atol=1e-12)
        for v in distances(x*0,y*0).values():
            for rule in ['k1','k3','0.5']:
                p=mass(v,np.array([[True,False,True]]),rule)
                np.testing.assert_allclose(p,[[[.5,0,.5],[.5,0,.5]]])

    def test_no_future_labels(self):
        rng=np.random.default_rng(42)
        t=np.r_[0:40,60:156]
        y,b=rng.normal(size=(2,len(t),12))
        paths=rng.normal(size=(len(t),2,7,12))
        p=rng.dirichlet(np.ones(7),size=(len(t),2))
        expected=combine(t,y,b,paths,p,48)[0]
        np.testing.assert_allclose(feedback(t,y,b,p,paths,48,40)[0],expected,atol=1e-8)
        changed=y.copy()
        changed[t[:,None]+np.arange(1,13)>90]+=500
        for freeze in [False,True]:
            for mad in [False,True]:
                orig=feedback(t,y,b,p,paths,48,40,freeze,mad)[0]
                pert=feedback(t,changed,b,p,paths,48,40,freeze,mad)[0]
                use=t>=0 if freeze else t<=90
                np.testing.assert_allclose(orig[use],pert[use],atol=1e-9)

    def test_strata_thresholds_are_not_fitted_on_test(self):
        s=np.arange(120.).reshape(10,12)
        p=np.tile([.5,.5],(10,1))
        g,n,m=strata(p,s,4)
        self.assertEqual(m,2.)
        self.assertTrue((n==2).all())
        self.assertTrue(g['high_concentrated'].all())
        self.assertFalse(g['low'].any())
