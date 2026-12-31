"""Tests for generalized Qwen MoE architectures: Qwen3.5-MoE, Qwen3-VL-MoE, Qwen3-MoE, Qwen2-MoE."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'backends' / 'smb') not in sys.path:
    sys.path.insert(0, str(ROOT / 'backends' / 'smb'))

from core import baseline, parameter_scope, resource_probe
from core.checkpoint_audit.checkpoints import Checkpoint, open_expert_checkpoint
from smb import adapter, cads_flow, common, data, engine, table_blocks


class _Dummy3DExperts(nn.Module):
    """Minimal 3D stacked experts block matching Qwen3.5-MoE / Qwen4-MoE."""

    def __init__(self, num_experts: int, d_model: int, d_ff: int):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * d_ff, d_model) * 0.02)
        self.down_proj = nn.Parameter(torch.randn(num_experts, d_model, d_ff) * 0.02)
        self.act_fn = F.silu

    def forward(self, hidden_states, top_k_index, top_k_weights):
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        out = torch.zeros_like(flat)
        idx = top_k_index.reshape(-1, top_k_index.shape[-1])
        w = top_k_weights.reshape(-1, top_k_weights.shape[-1])
        for e in range(self.gate_up_proj.shape[0]):
            mask = (idx == e).any(dim=-1)
            if not mask.any():
                continue
            proj = F.linear(flat[mask], self.gate_up_proj[e])
            g, u = proj.chunk(2, dim=-1)
            y = F.linear(self.act_fn(g) * u, self.down_proj[e])
            wt = (w[mask] * (idx[mask] == e).to(w.dtype)).sum(dim=-1, keepdim=True)
            out[mask] += y * wt
        return out.reshape_as(hidden_states)


class _DummyQwen35MoeLayer(nn.Module):
    def __init__(self, num_experts: int, d_model: int, d_ff: int):
        super().__init__()
        self.layer_type = 'linear_attention'
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(d_model, num_experts, bias=False)
        self.mlp.shared_expert_gate = nn.Linear(d_model, 1, bias=False)
        self.mlp.shared_expert = nn.Module()
        self.mlp.shared_expert.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.mlp.shared_expert.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.mlp.shared_expert.down_proj = nn.Linear(d_ff, d_model, bias=False)
        self.mlp.experts = _Dummy3DExperts(num_experts, d_model, d_ff)

    def forward(self, hidden_states, **kwargs):
        h = self.self_attn.q_proj(hidden_states)
        # Route tokens only to experts 0 and 1 (leaving experts 2, 3 unrouted)
        bsz, seq, _ = h.shape
        top_k_idx = torch.zeros((bsz, seq, 2), dtype=torch.long, device=h.device)
        top_k_idx[..., 1] = 1
        top_k_w = torch.full((bsz, seq, 2), 0.5, dtype=h.dtype, device=h.device)
        moe_out = self.mlp.experts(h, top_k_idx, top_k_w)
        se = self.mlp.shared_expert
        se_out = se.down_proj(F.silu(se.gate_proj(h)) * se.up_proj(h))
        return h + moe_out + se_out


class _DummyQwen35MoeVLM(nn.Module):
    def __init__(self, num_experts=4, d_model=8, d_ff=6, vocab=16):
        super().__init__()
        self.config = SimpleNamespace(
            model_type='qwen3_5_moe',
            text_config=SimpleNamespace(hidden_size=d_model),
            vision_config=SimpleNamespace(hidden_size=d_model),
        )
        self.model = nn.Module()
        self.model.visual = nn.Module()
        vb = nn.Module()
        vb.attn = nn.Module()
        vb.attn.qkv = nn.Linear(d_model, d_model, bias=False)
        self.model.visual.blocks = nn.ModuleList([vb])
        self.model.visual.merger = nn.Module()
        self.model.visual.merger.proj = nn.Linear(d_model, d_model, bias=False)
        self.model.language_model = nn.Module()
        self.model.language_model.embed_tokens = nn.Embedding(vocab, d_model)
        self.model.language_model.layers = nn.ModuleList([_DummyQwen35MoeLayer(num_experts, d_model, d_ff)])
        self.model.language_model.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)


class _DummyUnpackedExpert(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _DummyQwen3MoeLayer(nn.Module):
    """Unpacked 2D nn.ModuleList MoE layer matching Qwen3-MoE / Qwen2-MoE.

    Routes strictly to experts 0 and 1, leaving experts 2 and 3 unrouted (0 tokens)
    to exercise sparse-routing safety. Returns a 1-tuple to also test tuple unwrap.
    """

    def __init__(self, num_experts: int, d_model: int, d_ff: int, return_tuple: bool = True):
        super().__init__()
        self.return_tuple = return_tuple
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.self_attn.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(d_model, num_experts, bias=False)
        self.mlp.experts = nn.ModuleList([_DummyUnpackedExpert(d_model, d_ff) for _ in range(num_experts)])

    def forward(self, hidden_states, **kwargs):
        h = self.self_attn.o_proj(self.self_attn.q_proj(hidden_states))
        # Deliberately route ONLY to experts 0 and 1 (experts 2..N-1 receive 0 tokens)
        out = h + 0.5 * self.mlp.experts[0](h) + 0.5 * self.mlp.experts[1](h)
        return (out,) if self.return_tuple else out


class _DummyQwen3MoeCausalLM(nn.Module):
    def __init__(self, model_type='qwen3_moe', num_experts=4, d_model=8, d_ff=6, vocab=16, return_tuple=True):
        super().__init__()
        self.config = SimpleNamespace(model_type=model_type, hidden_size=d_model)
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, d_model)
        self.model.layers = nn.ModuleList([_DummyQwen3MoeLayer(num_experts, d_model, d_ff, return_tuple=return_tuple)])
        self.model.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)


def _write_checkpoint(root: Path, config: dict, tensors: dict[str, torch.Tensor]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    save_file({k: v.detach().cpu().to(torch.bfloat16).contiguous() for k, v in tensors.items()}, str(root / 'model.safetensors'))
    return root


class TestQwenMoeGeneralized(unittest.TestCase):
    def test_presets_exist_and_validate(self):
        expected_methods = [
            'calibflow', 'cads-flow', 'cads-flow-irls', 'wudi', 'mean', 'ta',
            'ta-svc', 'ta-csp', 'mean-svc', 'mean-csp', 'regmean', 'regmean-plusplus',
            'modulefit', 'esm', 'expert-merging-plus', 'optmerge', 'poe-ebm',
        ]
        for scope_name in ('qwen35-moe', 'qwen-moe'):
            for m in expected_methods:
                pol = parameter_scope.preset(scope_name, m)
                self.assertEqual(pol['schema_version'], 1)
                self.assertTrue(pol.get('slice_3d_regex'))

    def test_supported_architectures_registry(self):
        archs = baseline.SUPPORTED_BASE_ARCHITECTURES
        self.assertEqual(archs[('gemma4_unified', ('Gemma4UnifiedForConditionalGeneration',))], 'gemma4_dense_vlm')
        self.assertEqual(archs[('qwen3_5_moe', ('Qwen3_5MoeForConditionalGeneration',))], 'qwen35_moe_vlm')
        self.assertEqual(archs[('qwen3_vl_moe', ('Qwen3VLMoeForConditionalGeneration',))], 'qwen3_vl_moe_vlm')
        self.assertEqual(archs[('qwen3_moe', ('Qwen3MoeForCausalLM',))], 'qwen3_moe_causal')
        self.assertEqual(archs[('qwen2_moe', ('Qwen2MoeForCausalLM',))], 'qwen2_moe_causal')

    def test_qwen35_moe_vlm_inventory_collect_and_calibflow(self):
        torch.manual_seed(7)
        model = _DummyQwen35MoeVLM(num_experts=4, d_model=8, d_ff=6, vocab=16).to(torch.bfloat16)
        base_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        e1_sd = {k: v.clone() for k, v in base_sd.items()}
        e2_sd = {k: v.clone() for k, v in base_sd.items()}
        # Perturb attention + expert 0 (routed) + expert 2 (unrouted)
        e1_sd['model.language_model.layers.0.self_attn.q_proj.weight'] += 0.05
        e2_sd['model.language_model.layers.0.self_attn.q_proj.weight'] -= 0.02
        e1_sd['model.language_model.layers.0.mlp.experts.gate_up_proj'][0] += 0.08
        e2_sd['model.language_model.layers.0.mlp.experts.gate_up_proj'][2] += 0.06
        e1_sd['model.language_model.layers.0.mlp.experts.down_proj'][0] += 0.04

        with tempfile.TemporaryDirectory() as td:
            cfg_doc = {
                'model_type': 'qwen3_5_moe',
                'architectures': ['Qwen3_5MoeForConditionalGeneration'],
                'text_config': {'hidden_size': 8},
                'vision_config': {'hidden_size': 8},
            }
            p_base = _write_checkpoint(Path(td) / 'base', cfg_doc, base_sd)
            p_e1 = _write_checkpoint(Path(td) / 'e1', cfg_doc, e1_sd)
            p_e2 = _write_checkpoint(Path(td) / 'e2', cfg_doc, e2_sd)

            pol = parameter_scope.preset('qwen35-moe', 'calibflow')
            parameter_scope.activate(pol)
            try:
                r_base = Checkpoint(p_base)
                r_e1 = open_expert_checkpoint(p_e1, r_base)
                r_e2 = open_expert_checkpoint(p_e2, r_base)

                blocks, scope = adapter.inventory(model, r_base.specs, solve_external_tables=True)
                by_key = {r['key']: r for r in scope}
                self.assertEqual(by_key['model.language_model.layers.0.mlp.gate.weight']['action'], 'copy_base')
                self.assertEqual(by_key['model.language_model.layers.0.mlp.shared_expert_gate.weight']['action'], 'copy_base')
                self.assertEqual(by_key['model.language_model.layers.0.mlp.experts.gate_up_proj']['action'], 'operator')
                self.assertEqual(by_key['model.language_model.layers.0.mlp.experts.down_proj']['action'], 'operator')

                layer_blk = [b for b in blocks if b['name'] == 'model.language_model.layers.0'][0]
                cached = {'row_0': {'h': torch.randn(1, 4, 8, dtype=torch.bfloat16), 'kw': {}}}
                rows = [{'id': 'row_0', 'role': 'e1'}]
                s1, _ = engine.collect(model, layer_blk, cached, rows, r_e1, r_base, 'calibflow', 2)
                s2, _ = engine.collect(model, layer_blk, cached, [{'id': 'row_0', 'role': 'e2'}], r_e2, r_base, 'calibflow', 2)
                # Experts 0 and 1 routed; experts 2 and 3 unrouted -> grams_per_slice[2] is None
                self.assertIsNotNone(s1['model.language_model.layers.0.mlp.experts.gate_up_proj']['grams_per_slice'][0])
                self.assertIsNone(s1['model.language_model.layers.0.mlp.experts.gate_up_proj']['grams_per_slice'][2])

                settings = {'cads_flow': {'init_mode': 'zero', 'trust_cap': 0.05, 'lambda_gen': 1.0, 'moe_lambda_ratio': 1.0, 'general_data': '/tmp/gen.jsonl'}}
                merged, _ = engine.combine(layer_blk, [s1, s2], [r_base, r_e1, r_e2], 'calibflow', settings, 'cpu', gen_stats=s1)
                gu = merged['model.language_model.layers.0.mlp.experts.gate_up_proj']
                # Untouched expert 3 stays exact base; unrouted expert 2 still merges cleanly without NaN
                self.assertTrue(torch.equal(gu[3], base_sd['model.language_model.layers.0.mlp.experts.gate_up_proj'][3]))
                self.assertTrue(torch.isfinite(gu).all())
                self.assertGreater((gu[0].float() - base_sd['model.language_model.layers.0.mlp.experts.gate_up_proj'][0].float()).abs().max().item(), 0.0)
            finally:
                parameter_scope.os.environ.pop('MERGE_PARAMETER_SCOPE_JSON', None)

    def test_qwen3_and_qwen2_causal_moe_unpacked_2d_with_unrouted_experts_and_tables(self):
        torch.manual_seed(11)
        for mtype, arch in (('qwen3_moe', 'Qwen3MoeForCausalLM'), ('qwen2_moe', 'Qwen2MoeForCausalLM')):
            model = _DummyQwen3MoeCausalLM(model_type=mtype, num_experts=4, d_model=8, d_ff=6, vocab=16, return_tuple=True).to(torch.bfloat16)
            base_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            e1_sd = {k: v.clone() for k, v in base_sd.items()}
            e2_sd = {k: v.clone() for k, v in base_sd.items()}
            e1_sd['model.layers.0.mlp.experts.0.gate_proj.weight'] += 0.05
            e2_sd['model.layers.0.mlp.experts.2.gate_proj.weight'] += 0.07  # unrouted expert!
            e1_sd['model.embed_tokens.weight'] += 0.02
            e2_sd['lm_head.weight'] += 0.03

            with tempfile.TemporaryDirectory() as td:
                cfg_doc = {'model_type': mtype, 'architectures': [arch], 'hidden_size': 8}
                p_base = _write_checkpoint(Path(td) / 'base', cfg_doc, base_sd)
                p_e1 = _write_checkpoint(Path(td) / 'e1', cfg_doc, e1_sd)
                p_e2 = _write_checkpoint(Path(td) / 'e2', cfg_doc, e2_sd)

                # Verify LoRA bidirectional prefix resolution for CausalLM (model.layers.* and model.language_model.layers.*)
                lora_dir = Path(td) / 'lora_e'
                lora_dir.mkdir()
                (lora_dir / 'adapter_config.json').write_text(json.dumps({
                    'peft_type': 'LORA', 'r': 2, 'lora_alpha': 4, 'target_modules': ['q_proj', 'gate_proj'],
                }), encoding='utf-8')
                save_file({
                    'base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight': torch.ones((2, 8), dtype=torch.bfloat16) * 0.01,
                    'base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight': torch.ones((8, 2), dtype=torch.bfloat16) * 0.02,
                    'base_model.model.model.layers.0.mlp.experts.0.gate_proj.lora_A.weight': torch.ones((2, 8), dtype=torch.bfloat16) * 0.01,
                    'base_model.model.model.layers.0.mlp.experts.0.gate_proj.lora_B.weight': torch.ones((6, 2), dtype=torch.bfloat16) * 0.02,
                }, str(lora_dir / 'adapter_model.safetensors'))

                pol = parameter_scope.preset('qwen-moe', 'calibflow')
                parameter_scope.activate(pol)
                try:
                    r_base = Checkpoint(p_base)
                    r_e1 = open_expert_checkpoint(p_e1, r_base)
                    r_e2 = open_expert_checkpoint(p_e2, r_base)
                    r_lora = open_expert_checkpoint(lora_dir, r_base)
                    self.assertTrue(r_lora.is_lora)
                    self.assertIn('model.layers.0.self_attn.q_proj.weight', r_lora.touched_keys)
                    self.assertIn('model.layers.0.mlp.experts.0.gate_proj.weight', r_lora.touched_keys)

                    # Verify family() and inventory() without visual tower
                    self.assertEqual(common.family('model.layers.0.mlp.experts.0.gate_proj.weight'), 'language')
                    self.assertEqual(common.family('model.embed_tokens.weight'), 'language')
                    blocks, scope = adapter.inventory(model, r_base.specs, solve_external_tables=True)
                    block_names = [b['name'] for b in blocks]
                    self.assertEqual(block_names, ['model.embed_tokens', 'model.layers.0', 'lm_head'])
                    by_key = {r['key']: r for r in scope}
                    self.assertEqual(by_key['model.layers.0.mlp.gate.weight']['action'], 'copy_base')

                    # Verify _offload_partitions & resource_probe on CausalLM
                    res, stream = adapter._offload_partitions(model)
                    self.assertEqual(len(stream), 1)
                    self.assertGreaterEqual(len(res), 3)  # embed_tokens, norm, lm_head
                    req_cfg = {
                        'experts': [{'id': 'e1'}, {'id': 'e2'}],
                        'samples_per_domain': 4,
                        'parameter_scope_policy': pol,
                        'settings': {'max_input_tokens': 32, 'cads_flow': {'visual_policy': 'exclude_text_only'}},
                    }
                    req_bytes, est = resource_probe.cads_memory(req_cfg, r_base)
                    self.assertTrue(est.get('block_offload'))
                    self.assertGreater(req_bytes, 0)

                    # Verify replay() unwraps tuple output cleanly and collect() tolerates unrouted 2D experts
                    layer_blk = [b for b in blocks if b['name'] == 'model.layers.0'][0]
                    cached = {'row_0': {'h': torch.randn(1, 4, 8, dtype=torch.bfloat16), 'kw': {}}}
                    replayed = adapter.replay(model, layer_blk, cached['row_0'])
                    self.assertEqual(tuple(replayed['h'].shape), (1, 4, 8))

                    s1, _ = engine.collect(model, layer_blk, cached, [{'id': 'row_0', 'role': 'e1'}], r_e1, r_base, 'calibflow', 2)
                    s2, _ = engine.collect(model, layer_blk, cached, [{'id': 'row_0', 'role': 'e2'}], r_e2, r_base, 'calibflow', 2)
                    # Expert 0 was routed; expert 2 was unrouted (0 tokens) without raising ValueError
                    self.assertGreater(s1['model.layers.0.mlp.experts.0.gate_proj.weight']['tokens'], 0)
                    self.assertEqual(s2['model.layers.0.mlp.experts.2.gate_proj.weight']['tokens'], 0)
                    self.assertTrue(s2['model.layers.0.mlp.experts.2.gate_proj.weight'].get('unrouted_moe_expert'))

                    # Combine with TR-CalibFlow + moe_lambda_ratio
                    settings = {'cads_flow': {'init_mode': 'zero', 'trust_cap': 0.05, 'lambda_gen': 1.0, 'moe_lambda_ratio': 0.5, 'general_data': '/tmp/gen.jsonl'}}
                    merged, metrics = engine.combine(layer_blk, [s1, s2], [r_base, r_e1, r_e2], 'calibflow', settings, 'cpu', gen_stats=s1)
                    k_unrouted = 'model.layers.0.mlp.experts.2.gate_proj.weight'
                    self.assertTrue(torch.isfinite(merged[k_unrouted]).all())
                    self.assertEqual(metrics[k_unrouted]['cads_flow']['alphas'], [0.0, 0.0])

                    # Verify table_blocks works for model.embed_tokens and lm_head (using model.norm)
                    tok_blk = [b for b in blocks if b['name'] == 'model.embed_tokens'][0]
                    head_blk = [b for b in blocks if b['name'] == 'lm_head'][0]
                    t_rows = [{'id': 'row_0', 'role': 'e1'}, {'id': 'row_1', 'role': 'e2'}]
                    batch_map = {
                        'row_0': {'input_ids': torch.tensor([[1, 2, 3, 4]], dtype=torch.long)},
                        'row_1': {'input_ids': torch.tensor([[2, 3, 5, 6]], dtype=torch.long)},
                    }
                    tok_vals, _ = table_blocks.run(
                        model, tok_blk, t_rows, ['e1', 'e2'], [r_base, r_e1, r_e2],
                        lambda r: batch_map[r['id']], {'regmean_alpha': 0.1}, method='calibflow',
                    )
                    self.assertIn('model.embed_tokens.weight', tok_vals)
                    head_cached = {
                        'row_0': {'h': torch.randn(1, 4, 8, dtype=torch.bfloat16)},
                        'row_1': {'h': torch.randn(1, 4, 8, dtype=torch.bfloat16)},
                    }
                    head_vals, _ = table_blocks.run(
                        model, head_blk, t_rows, ['e1', 'e2'], [r_base, r_e1, r_e2],
                        lambda r: batch_map[r['id']], {'regmean_alpha': 0.1}, cached=head_cached, method='calibflow',
                    )
                    self.assertIn('lm_head.weight', head_vals)
                finally:
                    parameter_scope.os.environ.pop('MERGE_PARAMETER_SCOPE_JSON', None)

    def test_text_only_tokenizer_encode(self):
        class _DummyTok:
            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
                # Reject multimodal list content just like text-only CausalLM templates
                for m in messages:
                    assert isinstance(m['content'], str), f'expected string content, got {type(m["content"])}'
                return 'USER:' + messages[-1]['content']

            def __call__(self, texts, return_tensors='pt'):
                return {'input_ids': torch.tensor([[1, 2, 3]], dtype=torch.long),
                        'attention_mask': torch.ones((1, 3), dtype=torch.long)}

        enc = data.encode(_DummyTok(), {'id': 'r0', 'question': 'hello', 'images': [], 'system': None}, {'max_input_tokens': 32})
        self.assertEqual(tuple(enc['input_ids'].shape), (1, 3))
        with self.assertRaises(ValueError):
            data.encode(_DummyTok(), {'id': 'r1', 'question': 'hi', 'images': ['/tmp/x.png'], 'system': None}, {'max_input_tokens': 32})

    def test_gram_cache_roundtrip_3d_moe_packed_slices(self):
        from smb.gram_cache import GramCache

        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / 'gcache'
            k2d = 'model.layers.0.self_attn.q_proj.weight'
            k3d = 'model.layers.0.mlp.experts.gate_up_proj'

            class _Anchor:
                specs = {
                    k2d: {'shape': [8, 8], 'file': 'a.safetensors'},
                    k3d: {'shape': [4, 16, 8], 'file': 'a.safetensors'},
                }
                root = Path(td)

            rows = [{'id': 'r0', 'role': 'e1'}]
            state = {
                'fixture_only': True,
                'encoded': {'r0': {'sha256': 'deadbeef'}},
                'sources': [{'weight_sha256': 'abc', 'assets': {'config.json': 'def'}}],
                'config': {
                    'base_path': '/m/base',
                    'settings': {
                        'max_pixels': 1, 'max_input_tokens': 128, 'dtype': 'bf16', 'attention': 'sdpa',
                        'invspec': {
                            'anchor_mode': 'anchor', 'anchor_model': '/m/base', 'gram_cache_dir': str(cdir),
                            'gram_mode': 'paper_prompt_norm', 'max_positions_per_prompt': 32,
                        },
                    },
                },
            }
            block = {'name': 'model.layers.0', 'linear_keys': [k2d, k3d]}
            gc_obj = GramCache(state, block, _Anchor())
            self.assertIsNone(gc_obj.load(rows))
            g2d = torch.eye(8, dtype=torch.float32)
            g_s0 = torch.eye(8, dtype=torch.float32) * 2.0
            g_s2 = torch.eye(8, dtype=torch.float32) * 3.0
            stats_in = {
                k2d: {'gram': g2d, 'tokens': 4, 'prompts': 1},
                k3d: {'grams_per_slice': [g_s0, None, g_s2, None], 'tokens': 6, 'prompts': 1, 'active_routed_slices': 2},
            }
            gc_obj.store(rows, stats_in)
            loaded = gc_obj.load(rows)
            self.assertIsNotNone(loaded)
            self.assertTrue(torch.equal(loaded[k2d]['gram'], g2d))
            gps = loaded[k3d]['grams_per_slice']
            self.assertEqual(len(gps), 4)
            self.assertTrue(torch.equal(gps[0], g_s0))
            self.assertIsNone(gps[1])
            self.assertTrue(torch.equal(gps[2], g_s2))
            self.assertIsNone(gps[3])
            self.assertEqual(loaded[k3d]['active_routed_slices'], 2)


if __name__ == '__main__':
    unittest.main()
