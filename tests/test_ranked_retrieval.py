import unittest
import numpy as np
import torch
from models.ranked_retrieval import Ranker,candidates,teacher,readout,train_one
from models.transfer import weights
from utils.windows import make_windows


class TestRanked(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.x=np.random.default_rng(85).normal(size=48*17)
        cls.w=make_windows(cls.x,(9,12,17),48)

    def test_params_and_mask(self):
        x,ok,path,_=candidates(self.w,48)
        self.assertTrue(ok[0,:3].all() and not ok[0,3:].any())
        for heads in (1,2):
            model=Ranker(heads)
            self.assertEqual(sum(p.numel() for p in model.parameters()),112)
            logp=model(torch.Tensor(x),torch.tensor(ok))
            np.testing.assert_allclose(logp.exp().sum(-1).detach(),1.,atol=1e-6)
            self.assertEqual(logp.exp()[0,:,3:].sum(),0.)
            if heads==1:
                torch.testing.assert_close(logp[:,0],logp[:,1])
            self.assertEqual(readout(logp,torch.Tensor(path)).shape,(len(x),2,12))

    def test_soft_label(self):
        path=torch.tensor([[[[2.],[8.],[0.]],[[7.],[3.],[0.]]]])
        target=teacher(path,torch.tensor([[2.]]),torch.tensor([[True,True,False]]))
        self.assertEqual(target.argmax(-1).tolist(),[[0,1]])
        self.assertEqual(target[:,:,2].sum(),0.)

    def test_causality(self):
        w=self.w
        change=w.origins[w.test][37]
        values=self.x.copy()
        values[change+1:]+=50.
        other=make_windows(values,(9,12,17),48)
        net=Ranker(2)
        def replay(a):
            x,ok,path,scale=candidates(a,48)
            logp=net(torch.Tensor(x),torch.tensor(ok))
            refs=readout(logp,torch.Tensor(path)).detach().numpy()
            active=a.validation | a.test
            t=a.origins[active]
            f,g=refs[active].transpose(1,0,2)
            base=a.recent[active,:1].repeat(12,axis=1)
            u,v=weights(t,a.target[active],base,f,g,.5**(4/48))
            return (base+u*(f-base)+v*(g-base))[t<=change]
        np.testing.assert_allclose(replay(w),replay(other))

    def test_training_excludes_replay(self):
        x,valid,p,_=candidates(self.w,48)
        y=torch.Tensor(self.w.target[:190])
        def fit(x,p):
            return train_one((torch.Tensor(x),torch.tensor(valid)),torch.Tensor(p),
                         y,torch.ones(2),150,40,2,.2,42,epochs=2)
        a=fit(x,p)
        x[190:]+=100.
        p[190:]+=50.
        b=fit(x,p)
        self.assertEqual(a[1:],b[1:])
        for name,value in a[0].items():
            torch.testing.assert_close(value,b[0][name],rtol=0,atol=0)
