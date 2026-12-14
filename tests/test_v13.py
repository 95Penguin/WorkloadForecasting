import unittest
import numpy as np
import torch
from experiments.main_v13 import pooled
from experiments.saraf_v13 import mmr,SOURCE,network
from models.ranked_retrieval import Ranker
from experiments.reporting.summary_v13 import contrasts, SCORES
import pandas as pd


class ReplicationChecks(unittest.TestCase):
    def test_stochastic_diversification(self):
        x=torch.linspace(1.,.2,100)[None].repeat(7,1)
        a=mmr(x,10,.6,.2,42)
        self.assertTrue(((a>0).sum(1)==10).all())
        self.assertTrue((a[:,0]>0).all())
        torch.testing.assert_close(a.sum(1),torch.ones(7))
        torch.testing.assert_close(a,mmr(x,10,.6,.2,42))
        self.assertFalse(torch.equal(a,mmr(x,10,.6,.2,7)))

    @unittest.skipUnless((SOURCE/'models/SARAF.py').exists(),'Optional SARAF checkout')
    def test_selection_matches_official_for_one_query(self):
        rt=network(24,10,48).rt
        sim=torch.linspace(.999,.01,115)
        torch.manual_seed(42)
        selected=rt.mmr_select(sim,10,.6,stationarity=.5)
        out=mmr(sim[:100][None],10,.6,.2,42)
        np.testing.assert_array_equal(np.sort(selected.numpy()),np.where(out.numpy()[0]>0)[0])

    def test_joint_pool_masks_invalid_days(self):
        net=Ranker(2)
        torch.set_num_threads(1)
        mask=torch.tensor([[True,False],[True,True]])
        x=torch.zeros((2,2,5))
        y=torch.tensor([[[[1.],[100.]],[[3.],[100.]]],[[[1.],[3.]],[[3.],[5.]]]])
        a=pooled(net,x,mask,y)
        y[0,:,1]=300.
        torch.testing.assert_close(a,pooled(net,x,mask,y))
        self.assertTrue(1<=a[0,0]<=3)

    def test_pairing(self):
        rows=[]
        for name,vals in [('v9',[.5,1.,1.]),('single',[1.,1.,1.])]:
            for i,v in enumerate(vals):
                row=dict(dataset='example',series=str(i),fold=1,protocol='warm',model=name)
                row.update({k:v for k in SCORES + [f'quarter{j}' for j in range(1,5)]})
                rows.append(row)
        r=contrasts(pd.DataFrame(rows)).iloc[0]
        self.assertEqual(r.wins,1)
        self.assertEqual(r.ties,2)
        self.assertAlmostEqual(r.z_mae,100/6)
