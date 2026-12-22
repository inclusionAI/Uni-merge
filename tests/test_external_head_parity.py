"""CPU reproduction of the audit's two-expert external RegMean head failure."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'backends/smb')]
from smb import adapter, cads_flow, engine, parallel
from regmean.regmean_tables import HEAD

LAYER = 'model.language_model.layers.0'
KEY = LAYER + '.proj.weight'


class Layer(nn.Module):
    layer_type = 'linear_attention'

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(2, 2, bias=False)

    def forward(self, x, **kwargs):
        return self.proj(x)


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = nn.Module()
        self.language_model.layers = nn.ModuleList([Layer()])

    def forward(self, x, **kwargs):
        return SimpleNamespace(last_hidden_state=self.language_model.layers[0](x))


def model():
    replica = nn.Module()
    replica.model = Backbone()
    replica.lm_head = nn.Linear(2, 2, bias=False)
    return replica.bfloat16().eval().requires_grad_(False)


class Reader:
    def __init__(self, name, linear, head):
        self.root = name
        self.values = {KEY: linear.bfloat16(), HEAD: head.bfloat16()}
        self.specs = {key: {'shape': list(w.shape), 'dtype': 'BF16'} for key, w in self.values.items()}

    def get(self, key):
        return self.values[key].clone()


class ExternalHeadParity(unittest.TestCase):
    def run_case(self, lanes, roles, *, resume=False, anchor=None, method='cads-flow'):
        identity = torch.eye(2)
        zero = torch.zeros_like(identity)
        experts = {'a': Reader('a', identity, identity),
                   'b': Reader('b', torch.tensor([[1., 1.], [1., -1.]]), 3 * identity)}
        readers = [Reader('base', zero, zero), *(experts[role] for role in roles)]
        inputs = {'a': identity[0].view(1, 1, 2), 'b': identity[1].view(1, 1, 2)}
        options = cads_flow.default_settings(method)
        if anchor:
            options.update(anchor_mode='anchor', anchor_model=anchor.root)
        blocks = [{'id': '000', 'name': LAYER, 'family': 'language', 'linear_keys': [KEY]},
                  {'id': '001', 'name': 'lm_head', 'family': 'language', 'linear_keys': [HEAD], 'table': True}]
        state = {'method': method, 'run_id': 'audit', 'blocks': blocks,
                 'samples': [{'role': role, 'id': role, 'images': []} for role in roles],
                 'scope': [{'key': k, 'shape': [2, 2]} for k in (KEY, HEAD)],
                 'config': {'experts': [{'role': role} for role in roles],
                            'settings': {'regmean_alpha': 0.3, 'cads_flow': options},
                            'parameter_scope_policy': {'expert_mean_keys': []}}}

        def run(limit=None):
            if lanes == 1:
                return engine.run_blocks(root, state, model(), readers, 'cpu', limit)
            pool = parallel.Replicas(state['config'], ['cpu'] * lanes)
            try:
                return parallel.run_blocks(root, state, pool, readers, limit)
            finally:
                pool.close()

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
                patch.object(adapter, 'load_model', side_effect=lambda *_: model()), \
                patch.object(engine, 'input_value', side_effect=lambda _, __, row: {'x': inputs[row['role']]}), \
                patch.object(engine, 'load_anchor', return_value=anchor):
            root = Path(tmp).resolve()
            if resume:
                self.assertFalse(run(limit=1))
            self.assertTrue(run())
            linear = engine.checked_block(root, state, blocks[0])[0][KEY]
            head = engine.checked_block(root, state, blocks[1])[0][HEAD]
            return linear, head

    def test_role_isolated_head_exact_on_every_lane_and_resume(self):
        # h_a = (1,0), h_b = (1,-1). Shrink only the off-diagonals by .3.
        a = torch.diag(torch.tensor([1., 0.], dtype=torch.float64))
        b = torch.tensor([[1., -.3], [-.3, 1.]], dtype=torch.float64)
        expected = torch.linalg.solve(a + b, a + 3 * b).T.bfloat16()
        reference = self.run_case(1, ('a', 'b'))[1]
        # The independent LU reference can leave a different FP64 residue at zero.
        torch.testing.assert_close(reference, expected, rtol=0, atol=1e-12)
        for lanes in (1, 2, 3):
            for roles in (('a', 'b'), ('b', 'a')):
                with self.subTest(lanes=lanes, roles=roles):
                    linear, head = self.run_case(lanes, roles)
                    self.assertTrue(torch.equal(head, reference), head)
                    self.assertTrue(torch.equal(linear, torch.tensor([[1.078125, .76171875],
                                                                      [.30078125, -.4375]]).bfloat16()))
                    _, resumed = self.run_case(lanes, roles, resume=True)
                    self.assertTrue(torch.equal(resumed, reference))

    def test_anchor_head_uses_anchor_activations_and_expert_weights(self):
        anchor = Reader('frozen', torch.eye(2), 37 * torch.eye(2))
        expected = torch.diag(torch.tensor([1., 3.])).bfloat16()
        for lanes in (1, 2, 3):
            _, head = self.run_case(lanes, ('b', 'a'), anchor=anchor, method='cads-flow-irls')
            self.assertTrue(torch.equal(head, expected))


if __name__ == '__main__':
    unittest.main()
