import copy
import math
import unittest
import torch

from empp.algorithm import (StreamBlend, ResidualMix, alignment_loss, blend, bounds,
                            coefficient_regularizer, importance_and_allocation, install_mix)
from empp.prepare import selected


class AlgorithmTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12); torch.set_num_threads(1)

    def test_blend_base_and_expert_endpoints(self):
        base = torch.randn(5, 7); delta = [torch.randn_like(base), torch.randn_like(base)]
        torch.testing.assert_close(blend(base, delta, torch.zeros(2, 1)), base, rtol=0, atol=0)
        torch.testing.assert_close(blend(base, delta, torch.tensor([[1.], [0.]])), base + delta[0])

    def test_chunk_scaling_matches_public_core(self):
        delta = torch.arange(35.).view(5, 7)
        coeff = torch.tensor([[0.1, 0.3, 0.7]])
        expected = torch.cat([part * alpha for part, alpha in zip(torch.chunk(delta.flatten(), 3), coeff[0])])
        torch.testing.assert_close(blend(torch.zeros_like(delta), [delta], coeff).flatten(), expected)

    def test_streaming_gradcheck_double(self):
        base = torch.randn(3, 5, dtype=torch.float64)
        deltas = tuple(torch.randn_like(base) for _ in range(2))
        raw = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda p: StreamBlend.apply(base, p, deltas), (raw,)))

    def test_gradients_match_plain_autograd(self):
        base = torch.randn(5, 7); ds = tuple(torch.randn_like(base) for _ in range(2))
        raw = torch.randn(2, 3, requires_grad=True); target = torch.randn_like(base)
        StreamBlend.apply(base, raw, ds).mul(target).sum().backward()
        actual = raw.grad.clone(); raw.grad = None
        parts = []
        for j, (lo, hi) in enumerate(bounds(35, 3)):
            parts.append(base.flatten()[lo:hi] + sum(raw[k, j].sigmoid() * d.flatten()[lo:hi] for k, d in enumerate(ds)))
        torch.cat(parts).view_as(base).mul(target).sum().backward()
        torch.testing.assert_close(actual, raw.grad)

    def test_cpu_saved_tensors_gradient(self):
        base = torch.randn(5, 7); raw = torch.randn(2, 1, requires_grad=True)
        with torch.autograd.graph.save_on_cpu():
            value = StreamBlend.apply(base, raw, (base + 1, base - 1))
            (value ** 2).sum().backward()
        self.assertGreater(float(raw.grad.abs().sum()), 0)

    def test_bf16_forward(self):
        base = torch.randn(6, 6).bfloat16(); ds = [torch.randn(6, 6), torch.randn(6, 6)]
        raw = torch.randn(2, 2, requires_grad=True)
        actual = StreamBlend.apply(base, raw, ds)
        self.assertEqual(actual.dtype, torch.bfloat16)
        actual.float().sum().backward()
        self.assertTrue(torch.isfinite(raw.grad).all())

    def test_fixed_zero_chunk_uses_prior_not_base(self):
        base = torch.zeros(2, 2); mix = ResidualMix([torch.ones_like(base), torch.ones_like(base)], 0, .3)
        self.assertFalse(mix.raw.requires_grad)
        torch.testing.assert_close(mix(base), torch.full_like(base, .6))

    def test_invalid_chunk(self):
        for count in (0, -1, 36):
            with self.assertRaises(ValueError):
                bounds(35, count)

    def test_no_silent_unused_chunk(self):
        with self.assertRaises(ValueError):
            bounds(7, 6)

    def test_delta_shape_rejected(self):
        with self.assertRaises(ValueError):
            blend(torch.zeros(2, 2), [torch.zeros(2, 3)], torch.ones(1, 1))

    def test_parameterized_linear_only_coeff_trains(self):
        model = torch.nn.Sequential(torch.nn.Linear(4, 4)).eval().requires_grad_(False)
        original = model[0].weight.clone()
        mix = install_mix(model, '0.weight', [torch.ones(4, 4), torch.zeros(4, 4)], 1, .3)
        opt = torch.optim.SGD([mix.raw], lr=.1)
        model(torch.ones(1, 4)).square().mean().backward(); opt.step()
        torch.testing.assert_close(model[0].parametrizations.weight.original, original, rtol=0, atol=0)
        self.assertIsNone(model[0].parametrizations.weight.original.grad)
        self.assertFalse(torch.allclose(mix.raw.sigmoid(), torch.full_like(mix.raw, .3)))

    def test_kl_matches_full_vocabulary_reference(self):
        s = torch.randn(1, 7, 19, requires_grad=True); t = torch.randn_like(s)
        h = torch.randn(1, 7, 4)
        actual, parts = alignment_loss(s, t, h, h, temperature=2, tile=3)
        expected = torch.nn.functional.kl_div((s/2).log_softmax(-1), (t/2).softmax(-1), reduction='sum') * 4 / 7
        torch.testing.assert_close(actual, expected)

    def test_kl_grad_matches_soft_target_ce(self):
        s = torch.randn(1, 7, 19, requires_grad=True); t = torch.randn_like(s); h = torch.zeros(1, 7, 4)
        actual, _ = alignment_loss(s, t, h, h)
        a = torch.autograd.grad(actual, s)[0]
        ce = -(t.softmax(-1) * s.log_softmax(-1)).sum(-1).mean()
        b = torch.autograd.grad(ce, s)[0]
        torch.testing.assert_close(a, b)

    def test_hidden_mse_and_temperature(self):
        x = torch.zeros(1, 2, 5); h = torch.ones(1, 2, 4)
        loss, parts = alignment_loss(x, x, h, h*0, hidden_weight=.3)
        self.assertAlmostEqual(float(loss), .3, places=6)

    def test_alignment_shape_fails(self):
        with self.assertRaises(ValueError):
            alignment_loss(torch.ones(1, 3, 4), torch.ones(1, 2, 4), torch.ones(1), torch.ones(1))

    def test_regularizer_paper_denominator(self):
        mix = ResidualMix([torch.ones(4), torch.ones(4)], 2, .3)
        with torch.no_grad():
            mix.raw.fill_(torch.logit(torch.tensor(.5)))
        self.assertAlmostEqual(float(coefficient_regularizer({'x': mix}, .3, 3, 2).detach()), 4 * .2 / 6, places=6)

    def test_importance_includes_parameter_count(self):
        stats = {'a': {'numel': 100, 'mean_abs': [1., 1.]}, 'b': {'numel': 900, 'mean_abs': [1., 1.]}}
        result = importance_and_allocation(stats, {k: [[.3], [.3]] for k in stats}, 1., 1.)
        self.assertAlmostEqual(result['importance']['b'], .9)
        self.assertEqual(result['counts'], {'a': 0, 'b': 1})
        self.assertLess(result['used_budget_per_expert'], result['requested_budget_per_expert'])

    def test_uniform_budget(self):
        stats = {str(i): {'numel': 100, 'mean_abs': [1., 1.]} for i in range(13)}
        output = importance_and_allocation(stats, {k: [[.3], [.3]] for k in stats}, 1., 0.)
        self.assertEqual(set(output['counts'].values()), {1})

    def test_zero_vectors_fail(self):
        with self.assertRaises(ValueError):
            importance_and_allocation({'a': {'numel': 10, 'mean_abs': [0., 0.]}}, {'a': [[.3], [.3]]})

    def test_scope_matches_language_visual_policy(self):
        import json, os
        from unittest.mock import patch
        from core.parameter_scope import preset
        spec = {'dtype': 'BF16'}
        # Default configs/with-vision/expert-merging-plus.json includes all non-MTP floating weights
        with patch.dict(os.environ, {'MERGE_PARAMETER_SCOPE_JSON': json.dumps(preset('with-vision', 'expert-merging-plus'))}):
            self.assertTrue(selected('model.visual.patch_embed.proj.weight', spec, 'e0_full_vlm_matched'))
            self.assertTrue(selected('model.visual.merger.norm.bias', spec, 'e0_full_vlm_matched'))
            self.assertTrue(selected('model.language_model.layers.0.linear_attn.A_log', spec, 'e0_full_vlm_matched'))
            self.assertFalse(selected('mtp.fc.weight', spec, 'e0_full_vlm_matched'))
            self.assertFalse(selected('model.visual.patch_embed.proj.weight', spec, 'language_only'))
        # Custom exclude_regex policy excludes norm/bias/embed_tokens as configured
        custom = dict(preset('with-vision', 'expert-merging-plus'), exclude_regex=['.*embed_tokens.*', '.*norm.*', '.*bias.*'])
        with patch.dict(os.environ, {'MERGE_PARAMETER_SCOPE_JSON': json.dumps(custom)}):
            self.assertTrue(selected('model.visual.patch_embed.proj.weight', spec, 'e0_full_vlm_matched'))
            self.assertFalse(selected('model.visual.merger.norm.bias', spec, 'e0_full_vlm_matched'))
            self.assertFalse(selected('model.language_model.layers.0.input_layernorm.weight', spec, 'e0_full_vlm_matched'))
            self.assertFalse(selected('model.language_model.embed_tokens.weight', spec, 'e0_full_vlm_matched'))


if __name__ == '__main__':
    unittest.main()
