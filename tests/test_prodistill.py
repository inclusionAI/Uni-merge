import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backends/smb'))

import torch
from smb.prodistill_weights import Coefficients

class Reader:
    def __init__(self, weight):
        self.weight=weight
    def get(self, key):
        return self.weight.clone()

class ProDistillTest(unittest.TestCase):
    def test_recomputed_attention_preserves_mask_and_gradients(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from smb import prodistill
        from transformers.models.qwen3_5.modeling_qwen3_5 import eager_attention_forward
        torch.manual_seed(42)
        module = SimpleNamespace(num_key_value_groups=2, training=False)
        shapes = [(1, 4, 11, 8), (1, 2, 13, 8), (1, 2, 13, 8)]
        qkv = [torch.randn(shape).requires_grad_() for shape in shapes]
        cloned = [x.detach().clone().requires_grad_() for x in qkv]
        mask = torch.zeros(1, 1, 11, 13).masked_fill(torch.ones(11, 13).bool().triu(1), float('-inf'))
        expected = eager_attention_forward(module, *qkv, mask, 8**-0.5)[0]
        with patch.object(prodistill, '_TRAIN_SCORE_TILE_BYTES', 4*4*13*3):
            result, _ = prodistill.training_attention(module, *cloned, mask, 8**-0.5)
        dy = torch.randn_like(expected)
        expected.backward(dy)
        result.backward(dy)
        torch.testing.assert_close(expected, result)
        for a, b in zip(qkv, cloned):
            torch.testing.assert_close(a.grad, b.grad)

    def test_gradient_matches_elementwise_autograd(self):
        base=torch.tensor([[1.,2.]])
        experts=[torch.tensor([[1.2,2.5]]),torch.tensor([[1.5,-1.]])]
        block=torch.nn.Linear(2,1,bias=False)
        c=Coefficients(block,'block',[Reader(x) for x in [base]+experts],'cpu',0.1)
        a=torch.nn.Parameter(torch.full((2,1,2),.5))
        opt=torch.optim.Adam([a],lr=.1,foreach=False)
        x=torch.tensor([[0.3,1.0]])
        for _ in range(3):
            ref=base+torch.sum(a*(torch.stack(experts)-base),dim=0)
            weights=c.materialize()
            w=weights['weight'].requires_grad_(True)
            torch.testing.assert_close(w,ref)
            (w@x.T).square().mean().backward()
            (ref@x.T).square().mean().backward()
            c.update(weights, False)
            opt.step()
            opt.zero_grad()
            torch.testing.assert_close(torch.stack(c.parameters),a)

if __name__=='__main__':unittest.main()
