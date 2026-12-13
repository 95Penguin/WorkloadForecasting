import unittest
from dataclasses import replace
import numpy as np
import torch
from torch.nn import functional as F
from models.ranked_retrieval import candidates
from models.siamese_v6 import make_input, TemporalDistance, build, gain_proxy, fit
from utils.windows import make_windows


class EncoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.x=np.random.default_rng(4).normal(size=18*48)
        cls.w=make_windows(cls.x,(11,14,18),48)

    def test_equivalent_to_convolution(self):
        x=torch.randn(9,8,8)
        layer=TemporalDistance(False)
        conv=F.conv1d(x.reshape(-1,1,8),layer.filter.weight[:,None,:],layer.filter.bias,stride=2)
        z=F.silu(conv).reshape(9,8,4,3)
        torch.testing.assert_close(layer(x),(z[:,1:]-z[:,:1]).abs().mean(-1))

    def test_split_stream_ignores_constant_shifts(self):
        seq=torch.randn(10,8,8)
        drift=torch.randn(10,8,1)*5
        net=build('split')
        torch.testing.assert_close(net.change(seq),net.change(seq+drift),atol=1e-6,rtol=1e-5)

    def test_no_unobserved_day_and_valid_shape(self):
        f,mask,_,_=candidates(self.w,48)
        raw=make_input(self.w,48,slice(None))
        self.assertTrue((raw[0,4:]==0).all())
        torch.testing.assert_close(raw[:,0],torch.Tensor(self.w.recent))
        for name,size in [('siamese',111),('split',112),('siamese_plus',176),('split_plus',172)]:
            net=build(name)
            self.assertEqual(sum(p.numel() for p in net.parameters()),size)
            p=net(raw,torch.Tensor(f),torch.tensor(mask)).exp()
            self.assertEqual(p[0,:,3:].sum(),0.)
            torch.testing.assert_close(p.sum(-1),torch.ones(len(raw),2))

    def test_teacher_uses_only_earlier_completed_outcomes(self):
        w=self.w
        origins=w.origins[w.train]
        tick=origins[len(origins)//2]
        target=w.target.copy()
        target[w.origins[:,None]+np.arange(1,13)>tick]+=500.
        a=gain_proxy(w,48)
        b=gain_proxy(replace(w,target=target),48)
        torch.testing.assert_close(a[origins<=tick],b[origins<=tick])
        self.assertTrue((a[0,3]==0).all())
        self.assertTrue((a[-1,3]==1).all())

    def test_checkpoint_blind_to_future(self):
        w=self.w
        f,m,p,_=candidates(w,48)
        n=int(w.train.sum())
        use=w.train|w.validation
        raw=make_input(w,48,use)
        stop=n+40
        def run():
            return fit('split_plus_gain',raw,torch.Tensor(f[use]),torch.tensor(m[use]),
                       torch.Tensor(p[use]),torch.Tensor(w.target[use][:stop]),torch.ones(2),
                       n,40,7,dict(lr=.012,batch=128,epochs=3,patience=2,gain_weight=.5),gain_proxy(w,48))
        a=run()
        raw[stop:]+=500.
        b=run()
        self.assertEqual(a[1:],b[1:])
        for key in a[0]:
            torch.testing.assert_close(a[0][key],b[0][key],rtol=0,atol=0)
