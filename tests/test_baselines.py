import hashlib
from pathlib import Path
import unittest
import numpy as np
import torch
if not (Path(__file__).resolve().parents[1]/'vendor/kae/models/model.py').is_file():
    raise unittest.SkipTest('The legacy baseline suite needs the optional KAE-Informer sources')
from train import MODELS, CONFIG
from baselines.raft import retrieval
from utils.windows import make_windows


class BaselineTest(unittest.TestCase):
    def test_frozen_archive(self):
        root=Path(__file__).resolve().parents[1]/'archive'
        for line in (root/'SHA256SUMS').read_text().splitlines():
            digest,name=line.split()
            self.assertEqual(digest,hashlib.sha256((root/name).read_bytes()).hexdigest())

    def test_dimensions(self):
        torch.set_num_threads(1)
        for name,config in CONFIG['grid'].items():
            for params in config:
                net = MODELS[name](**{k:v for k,v in params.items() if k!='lr'}).eval()
                if name=='kae':
                    self.assertGreater(sum(p.numel() for p in net.parameters()),0)
                    continue
                x=torch.ones((2,params['length']))
                rest=([torch.ones((2,12//g)) for g in [4,2,1]] if name=='raft'
                      else [torch.arange(2)])
                with torch.no_grad():
                    y=net(x,*rest)
                self.assertEqual(y.shape,(2,12))
                self.assertTrue(torch.isfinite(y).all())

    def test_raft_uses_train_targets_only(self):
        w=make_windows(np.random.default_rng(12).normal(size=48*18),(11,14,18),48)
        _,paths,_=retrieval(w,96)
        w.target[~w.train]=np.nan
        _,other,_=retrieval(w,96)
        for a,b in zip(paths,other):
            torch.testing.assert_close(a,b)

    def test_dlinear_equations(self):
        net=MODELS['dlinear'](288)
        x=torch.randn(3,288)
        y=net(x,None)
        torch.testing.assert_close(y,x.mean(1,keepdim=True).expand(3,12),atol=1e-6,rtol=1e-5)

    def test_refactor_preserves_pilot_networks(self):
        """Lock precision of default architectures despite the module split."""
        import sys
        from unittest.mock import patch
        root=Path(__file__).resolve().parents[1]
        with patch.object(sys,'path',[str(root/'archive'),*sys.path]):
            from archive import baselines as legacy
            from archive import kae as previous_kae
            from archive import targeted_v3 as previous_raft
        x=torch.randn(3,888)
        origins=torch.arange(3)
        for name,old_name in [('lstm','lstm'),('nlinear','nlinear'),('dlinear','dlinear'),
                              ('cycle','cyclenet'),('patch','patchtst_small')]:
            old=legacy.MODELS[old_name](888).eval()
            new=MODELS[name](**{k:v for k,v in CONFIG['grid'][name][0].items() if k!='lr'}).eval()
            new.load_state_dict(old.state_dict())
            with torch.no_grad():
                expected=old(x,origins)
                actual=new(x[:,-48:] if name=='lstm' else x,origins)
                torch.testing.assert_close(actual,expected)
        MODELS['kae']().load_state_dict(previous_kae.KAE().state_dict())
        before=previous_raft.RAFT()
        after=MODELS['raft']()
        after.load_state_dict(before.state_dict())
        data=[torch.randn(3,h) for h in (3,6,12)]
        torch.testing.assert_close(after(x[:,:96],*data),before(x[:,:96],data))
