import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'backends/smb'), str(ROOT/'backends/pmb'), str(ROOT/'backends/empp')]
from regmean.regmean_tables import HEAD, TOKEN, POSITION
from smb import esm_tables
from smb.kernels import esm_basis, esm_merge
from empp.algorithm import ResidualMix
from pmb.kernels import poe


class Tables(unittest.TestCase):
    def test_table_displacements(self):
        torch.manual_seed(12)
        weights = [torch.randn(9,4) for _ in range(3)]
        readers = [SimpleNamespace(get=lambda key,w=w:w) for w in weights]
        model = torch.nn.Linear(1,1)
        model.config = SimpleNamespace()
        hidden = torch.randn(1,8,4)
        class Backbone(torch.nn.Module):
            def forward(self, **kwargs):
                return SimpleNamespace(last_hidden_state=hidden)
        model.model = Backbone()
        ids = torch.tensor([[0,2,2,3,5,6,7,8]])
        interp = torch.rand(8,9); interp /= interp.sum(1,keepdim=True)
        class Position:
            count=8
            sum_gram=interp.T @ interp
            def __init__(self, vision): pass
            def __enter__(self): return self
            def __exit__(self,*args): pass
        model.model.visual=torch.nn.Identity()
        batch={'input_ids':ids,'attention_mask':torch.ones_like(ids)}
        for key in (HEAD,TOKEN,POSITION):
            deltas=[]; bases=[]; spectra=[]
            for w in weights[1:]:
                d=w-weights[0]
                if key==HEAD:
                    x=hidden[0] @ d.T
                    # Use the implementation's same thin QR basis orientation.
                    basis,ev=esm_basis(d,hidden[0].T@hidden[0],8,'input',2)
                    projected=basis.T@(x.T@x/7)@basis
                    torch.testing.assert_close(projected.diag(),ev)
                else:
                    x=d[ids[0]] if key==TOKEN else interp@d
                    d=d.T
                    basis,ev=esm_basis(d,x.T@x,8,'output',2)
                deltas.append(d);bases.append(basis);spectra.append(ev)
            expected=esm_merge(deltas,bases,spectra)
            if key!=HEAD: expected=expected.T
            with patch.object(esm_tables.adapter,'install_source'), patch.object(esm_tables.adapter,'capture'), patch.object(esm_tables,'PositionGramCollector',Position):
                values,meta=esm_tables.run(model,key,[[{'images':[1]}]]*2,readers,lambda row:batch)
            torch.testing.assert_close(values[key],expected,atol=1e-4,rtol=1e-4)
            self.assertEqual(meta[key]['token_counts'],[8,8])

    def test_coefficients_and_row_blocks(self):
        for shape in [(5,), (7,3), (3,2,1,2,2)]:
            base=torch.ones(shape)
            mix=ResidualMix([base,2*base],1,.5)
            mix(base).sum().backward()
            self.assertTrue((mix.raw.grad>0).all())
        out,stats=poe([torch.randn(9,4),torch.randn(9,4)],4,2,.001,.001)
        self.assertEqual(tuple(out.shape),(9,4))
        self.assertEqual(stats['all_rows_processed'],9)
