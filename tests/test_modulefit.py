"""Unit, fast-path equivalence, and multi-process torchrun distributed tests for SMB ModuleFit."""
import copy
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from PIL import Image
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'backends/smb') not in sys.path:
    sys.path.insert(0, str(ROOT / 'backends/smb'))

from core import parameter_scope as scope
from core.checkpoint_audit.checkpoints import Checkpoint
from smb import adapter, engine, modulefit, parallel


def _tiny_qwen_fixture(root: Path, steps: int = 2):
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
    torch.manual_seed(2026)
    qcfg = Qwen3_5Config(
        image_token_id=60,
        vision_start_token_id=61,
        vision_end_token_id=62,
        video_token_id=59,
        text_config={
            'vocab_size': 64,
            'hidden_size': 32,
            'intermediate_size': 64,
            'num_hidden_layers': 2,
            'num_attention_heads': 2,
            'num_key_value_heads': 1,
            'head_dim': 16,
            'layer_types': ['linear_attention', 'full_attention'],
            'linear_conv_kernel_dim': 4,
            'linear_key_head_dim': 8,
            'linear_value_head_dim': 8,
            'linear_num_key_heads': 2,
            'linear_num_value_heads': 2,
            'max_position_embeddings': 128,
            'partial_rotary_factor': 1.0,
            'bos_token_id': 1,
            'eos_token_id': 2,
            'pad_token_id': 0,
            'rope_parameters': {
                'rope_type': 'default',
                'rope_theta': 10000.0,
                'mrope_section': [2, 3, 3],
                'mrope_interleaved': True,
                'partial_rotary_factor': 1.0,
            },
        },
        vision_config={
            'depth': 1,
            'hidden_size': 16,
            'intermediate_size': 32,
            'num_heads': 2,
            'out_hidden_size': 32,
            'patch_size': 2,
            'temporal_patch_size': 1,
            'spatial_merge_size': 2,
            'num_position_embeddings': 16,
        },
    )
    base_model = Qwen3_5ForConditionalGeneration(qcfg).to(torch.bfloat16).eval()
    paths = {}
    for idx, role in enumerate(('base', 'perception', 'ocr')):
        m = copy.deepcopy(base_model)
        if idx > 0:
            with torch.no_grad():
                for param in m.parameters():
                    if param.is_floating_point():
                        param.add_((torch.randn_like(param) * 0.05 * idx).to(param.dtype))
        d = root / role
        d.mkdir()
        m.config.architectures = ['Qwen3_5ForConditionalGeneration']
        m.config.save_pretrained(d)
        m.generation_config.save_pretrained(d)
        save_file({k: v.detach().contiguous() for k, v in m.state_dict().items()}, str(d / 'model.safetensors'))
        paths[role] = d

    rows, values = [], {}
    for idx, role in enumerate(('perception', 'ocr')):
        img_path = root / f'{role}.png'
        Image.new('RGB', (8, 8), (idx * 20 + 10, 0, 0)).save(img_path)
        img_sha = engine.sha(img_path)
        for s_idx in range(2):
            rid = f'{role}_{s_idx}'
            rows.append({
                'id': rid,
                'role': role,
                'images': [str(img_path)],
                'image_sha256': {str(img_path): img_sha},
                'reference_answer_consumed': False,
            })
            extra_text = [5 + s_idx, 9 + idx] if s_idx == 0 else [7, 8, 11, 12]
            ids = torch.tensor([[1, 61, 60, 60, 60, 60, 62, *extra_text, 2]], dtype=torch.long)
            values[rid] = {
                'input_ids': ids,
                'attention_mask': torch.ones_like(ids),
                'mm_token_type_ids': ids.eq(60).long(),
                'pixel_values': (torch.arange(192).reshape(16, 12).float() + idx * 3 + s_idx) / 200.0,
                'image_grid_thw': torch.tensor([[1, 4, 4]], dtype=torch.long),
            }

    cfg = json.loads((ROOT / 'backends/smb/configs/esm.json').read_text())
    cfg['base_path'] = str(paths['base'])
    cfg['experts'] = [
        {'id': 'perception', 'role': 'perception', 'path': str(paths['perception'])},
        {'id': 'ocr', 'role': 'ocr', 'path': str(paths['ocr'])},
    ]
    cfg['training_sources'] = {
        'perception': str(root / 'perception.jsonl'),
        'ocr': str(root / 'ocr.jsonl'),
    }
    for f in cfg['training_sources'].values():
        Path(f).write_text('{}\n{}\n', encoding='utf-8')
    cfg['compatibility'] = None
    cfg['samples_per_domain'] = 2
    cfg['sampling_pool_per_domain'] = 2
    cfg['settings']['cpu_threads'] = 1
    cfg['settings']['regmean_alpha'] = 0.3
    cfg['settings']['modulefit'] = {
        'steps': steps,
        'lr': 5e-3,
        'block_lr': 2.5e-3,
        'lr_decay_every': 100,
        'lr_multiplier': 0.5,
        'stages': ['linear', 'attention', 'ffn', 'block'],
        'token_chunk': 5,
        'pack_target_tokens': 24,
        'pack_max_seqs': 2,
    }
    return cfg, (rows, values), paths


class ModuleFitUnitTests(unittest.TestCase):
    def test_recomputed_attention_registration(self):
        from transformers import Qwen3_5Config
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention, Qwen3_5VisionAttention
        from smb.training_attention import RECOMPUTE_ATTN_IMPL, configure_training_attention, training_attention

        config = Qwen3_5Config(
            text_config={'hidden_size': 32, 'num_attention_heads': 2, 'num_key_value_heads': 1, 'head_dim': 16},
            vision_config={'hidden_size': 16, 'num_heads': 2},
        )
        config.text_config._attn_implementation = 'eager'
        config.vision_config._attn_implementation = 'eager'
        block = torch.nn.ModuleList([
            Qwen3_5Attention(config.text_config, layer_idx=0),
            Qwen3_5VisionAttention(config.vision_config),
        ])
        configure_training_attention(block)
        self.assertEqual(RECOMPUTE_ATTN_IMPL, 'smb_recompute_eager')
        self.assertIs(ALL_ATTENTION_FUNCTIONS[RECOMPUTE_ATTN_IMPL], training_attention)
        for attention, original in zip(block, (config.text_config, config.vision_config)):
            self.assertIsNot(attention.config, original)
            self.assertEqual(attention.config._attn_implementation, RECOMPUTE_ATTN_IMPL)
            self.assertEqual(original._attn_implementation, 'eager')

    def test_recomputed_attention_preserves_mask_and_gradients(self):
        from types import SimpleNamespace
        from smb import training_attention
        from transformers.models.qwen3_5.modeling_qwen3_5 import eager_attention_forward
        torch.manual_seed(42)
        module = SimpleNamespace(num_key_value_groups=2, training=False)
        shapes = [(1, 4, 11, 8), (1, 2, 13, 8), (1, 2, 13, 8)]
        qkv = [torch.randn(shape).requires_grad_() for shape in shapes]
        cloned = [x.detach().clone().requires_grad_() for x in qkv]
        mask = torch.zeros(1, 1, 11, 13).masked_fill(torch.ones(11, 13).bool().triu(1), float('-inf'))
        expected = eager_attention_forward(module, *qkv, mask, 8**-0.5)[0]
        with patch.object(training_attention, '_TRAIN_SCORE_TILE_BYTES', 4*4*13*3):
            result, _ = training_attention.training_attention(module, *cloned, mask, 8**-0.5)
        dy = torch.randn_like(expected)
        expected.backward(dy)
        result.backward(dy)
        torch.testing.assert_close(expected, result)
        for a, b in zip(qkv, cloned):
            torch.testing.assert_close(a.grad, b.grad)

    def setUp(self):
        self.old_scope = scope.os.environ.get('MERGE_PARAMETER_SCOPE_JSON')

    def tearDown(self):
        if self.old_scope is None:
            scope.os.environ.pop('MERGE_PARAMETER_SCOPE_JSON', None)
        else:
            scope.os.environ['MERGE_PARAMETER_SCOPE_JSON'] = self.old_scope

    def test_defaults_100_steps_and_token_class_balancing(self):
        self.assertEqual(modulefit.DEFAULT_SETTINGS['steps'], 100)
        self.assertEqual(modulefit.DEFAULT_SETTINGS['lr_decay_every'], 100)
        self.assertEqual(modulefit.DEFAULT_SETTINGS['token_chunk'], 65536)
        self.assertEqual(modulefit.DEFAULT_SETTINGS['pack_target_tokens'], 32768)
        self.assertEqual(modulefit.DEFAULT_SETTINGS['pack_max_seqs'], 16)
        self.assertAlmostEqual(modulefit.DEFAULT_SETTINGS['lr'], 2e-6)
        self.assertAlmostEqual(modulefit.DEFAULT_SETTINGS['block_lr'], 1e-6)
        for st in (0, 50, 99):
            self.assertAlmostEqual(modulefit.update_lr(2e-6, st, 100, 0.5), 2e-6)
            self.assertAlmostEqual(modulefit.update_lr(1e-6, st, 100, 0.5), 1e-6)
        self.assertAlmostEqual(modulefit.update_lr(2e-6, 100, 100, 0.5), 1e-6)

        ids = torch.tensor([1, 60, 60, 60, 60, 10, 11, 2])
        specials = torch.tensor([1, 2, 61, 62])
        w, counts = modulefit.group_weights(ids, 60, specials)
        self.assertEqual(counts.tolist(), [4, 2, 2])
        self.assertAlmostEqual(float(w.sum().item()), 1.0, places=6)
        self.assertAlmostEqual(float(w[1:5].sum().item()), 1.0 / 3.0, places=6)
        self.assertAlmostEqual(float(w[5:7].sum().item()), 1.0 / 3.0, places=6)
        self.assertAlmostEqual(float((w[0] + w[7]).item()), 1.0 / 3.0, places=6)

        ids_txt = torch.tensor([1, 10, 11, 12, 2])
        w_txt, c_txt = modulefit.group_weights(ids_txt, 60, specials)
        self.assertEqual(c_txt.tolist(), [0, 3, 2])
        self.assertAlmostEqual(float(w_txt[1:4].sum().item()), 0.5, places=6)
        self.assertAlmostEqual(float((w_txt[0] + w_txt[4]).item()), 0.5, places=6)

        target_3d = torch.tensor([[[2.0, 2.0], [1.0, 3.0], [4.0, 0.0], [1.0, 1.0], [2.0, 0.0]]])
        rel_w, lo, hi = modulefit.relative_weights(target_3d, w_txt, block_name='b0', role='ocr', sample_id='s0')
        self.assertEqual((lo, hi), (1.0, 8.0))
        torch.testing.assert_close(rel_w, w_txt / torch.tensor([4.0, 5.0, 8.0, 1.0, 2.0]))
        rel_w2d, _, _ = modulefit.relative_weights(target_3d.squeeze(0), w_txt, block_name='b0', role='ocr', sample_id='s0')
        torch.testing.assert_close(rel_w2d, rel_w)

    def test_catbal_regmeanpp_closed_form_kkt_and_dead_dims(self):
        torch.manual_seed(1234)
        d_out, d_in = 24, 16
        base_w = torch.randn(d_out, d_in, dtype=torch.bfloat16)
        exp_w0 = (base_w.float() + 0.2 * torch.randn(d_out, d_in)).to(torch.bfloat16)
        exp_w1 = (base_w.float() - 0.15 * torch.randn(d_out, d_in)).to(torch.bfloat16)
        mean_w = ((exp_w0.float() + exp_w1.float()) * 0.5).to(torch.bfloat16)
        roles = ['perception', 'ocr']
        sample_counts = [2, 2]
        G_tot = [torch.zeros((d_in, d_in), dtype=torch.float64) for _ in range(2)]

        for e in range(2):
            for s in range(2):
                T = 9 + e * 3 + s
                x = torch.randn(T, d_in, dtype=torch.bfloat16) * (1.5 if e == 0 else 0.4)
                x[:, -2] = 0.0
                x[:, -1] = torch.tensor([5e-7 if i % 2 == 0 else -5e-7 for i in range(T)], dtype=x.dtype)
                w = torch.softmax(torch.randn(T), dim=0)
                modulefit.accumulate_catbal_gram(G_tot[e], x, w, chunk_size=4)

        w_solved, curve, meta = modulefit.solve_linear_catbal_regmeanpp(
            mean_w, base_w, [exp_w0, exp_w1], G_tot,
            sample_counts=sample_counts, roles=roles, alpha=0.3,
            device='cpu', label='test_catbal_lin',
        )
        self.assertEqual(meta['solver'], 'catbal_native_regmean_plusplus')
        self.assertEqual(meta['dead_dims'], 2)
        self.assertLess(meta['kkt_rel_residual'], 1e-10)
        self.assertEqual([c['step'] for c in curve], [0, 1])
        self.assertLessEqual(curve[1]['mean_loss'], curve[0]['mean_loss'])
        torch.testing.assert_close(w_solved[:, -2:], base_w[:, -2:], rtol=0, atol=0)

    def test_catbal_cpu_fp64_oom_fallback(self):
        rng = torch.Generator().manual_seed(12)
        base = torch.randn(5, 8, generator=rng).bfloat16()
        experts = [torch.randn(5, 8, generator=rng).bfloat16() for _ in range(16)]
        inputs = [torch.randn(12, 8, generator=rng, dtype=torch.float64) for _ in experts]
        grams = [x.T @ x for x in inputs]
        kwargs = dict(sample_counts=[1] * len(experts), roles=[str(i) for i in range(len(experts))],
                      alpha=0.3, label='high_k')
        reference = modulefit.solve_linear_catbal_regmeanpp(base, base, experts, grams, device='cpu', **kwargs)
        actual_solver = modulefit._solve_linear_catbal_regmeanpp

        def allocation_failure(*args, device, **options):
            if torch.device(device).type == 'cuda':
                raise torch.cuda.OutOfMemoryError('injected allocation failure')
            return actual_solver(*args, device=device, **options)

        with patch.object(modulefit, '_solve_linear_catbal_regmeanpp', side_effect=allocation_failure) as solve, \
                patch.object(torch.cuda, 'device'), patch.object(torch.cuda, 'empty_cache'):
            fallback = modulefit.solve_linear_catbal_regmeanpp(base, base, experts, grams, device='cuda:0', **kwargs)
            self.assertEqual([call.kwargs['device'].type for call in solve.call_args_list], ['cuda', 'cpu'])
        self.assertTrue(torch.allclose(fallback[0].float(), reference[0].float(), atol=1e-6, rtol=1e-5))
        self.assertEqual(fallback[1:], reference[1:])
        if torch.cuda.is_available():
            gpu = modulefit.solve_linear_catbal_regmeanpp(base, base, experts, grams, device='cuda:0', **kwargs)
            self.assertTrue(torch.allclose(gpu[0].float(), reference[0].float(), atol=1e-6, rtol=1e-5))

        # Exercise the proactive wide-input branch without allocating a huge Gram.
        wide = torch.empty(1, 10000)
        with patch.object(modulefit, '_solve_linear_catbal_regmeanpp', return_value=reference) as solve, \
                patch.object(torch.cuda, 'device'), patch.object(torch.cuda, 'empty_cache'):
            modulefit.solve_linear_catbal_regmeanpp(wide, wide, experts, grams, device='cuda:0', **kwargs)
            self.assertEqual(solve.call_args.kwargs['device'].type, 'cpu')

    def test_packed_fast_path_matches_eager_per_sample_loss_and_grads(self):
        """Verify packed sequence groups + SDPA causal-None + precomputed norms match eager per-sample loss & grads."""
        from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
        torch.manual_seed(77)
        qcfg = Qwen3_5Config(
            image_token_id=60, vision_start_token_id=61, vision_end_token_id=62, video_token_id=59,
            text_config={
                'vocab_size': 64, 'hidden_size': 32, 'intermediate_size': 64, 'num_hidden_layers': 2,
                'num_attention_heads': 2, 'num_key_value_heads': 1, 'head_dim': 16,
                'layer_types': ['linear_attention', 'full_attention'],
                'linear_conv_kernel_dim': 4, 'linear_key_head_dim': 8, 'linear_value_head_dim': 8,
                'linear_num_key_heads': 2, 'linear_num_value_heads': 2, 'max_position_embeddings': 128,
            },
            vision_config={
                'depth': 1, 'hidden_size': 16, 'intermediate_size': 32, 'num_heads': 2,
                'out_hidden_size': 32, 'patch_size': 2, 'temporal_patch_size': 1, 'spatial_merge_size': 2,
                'num_position_embeddings': 16,
            },
        )
        qcfg._attn_implementation = 'eager'
        qcfg.text_config._attn_implementation = 'eager'
        qcfg.vision_config._attn_implementation = 'eager'
        model = Qwen3_5ForConditionalGeneration(qcfg).to(torch.float32).eval()

        # Check both language blocks (linear_attention & full_attention) and vision block 0
        for bname, bfamily in (
            ('model.language_model.layers.0', 'language'),
            ('model.language_model.layers.1', 'language'),
            ('model.visual.blocks.0', 'vision'),
        ):
            blk_mod = model.get_submodule(bname)
            sel_keys = {f'{bname}.{k}' for k, p in blk_mod.named_parameters() if p.ndim == 2}
            p_list = [p for k, p in blk_mod.named_parameters() if p.ndim == 2]
            p_tuple = tuple(p_list)
            for p in p_list:
                p.requires_grad_(True)

            cached_samples = []
            items_ref = []
            for s_idx, seq_l in enumerate((6, 9, 5)):
                if bfamily == 'language':
                    h = torch.randn(1, seq_l, 32)
                    pos = torch.arange(seq_l).view(1, 1, seq_l).expand(3, 1, seq_l)
                    pe = model.model.language_model.rotary_emb(h, pos)
                    c_entry = {'h': h, 'kw': {'position_ids': pos, 'position_embeddings': pe}}
                    y = torch.randn(1, seq_l, 32)
                else:
                    h = torch.randn(seq_l, 16)
                    cu = torch.tensor([0, seq_l], dtype=torch.int32)
                    pe = (torch.randn(seq_l, 8), torch.randn(seq_l, 8))
                    c_entry = {'h': h, 'kw': {'cu_seqlens': cu, 'position_embeddings': pe}}
                    y = torch.randn(seq_l, 16)
                w = torch.softmax(torch.randn(seq_l), dim=0)
                cached_samples.append((s_idx % 2, c_entry, y, w))

            blk_desc = {'name': bname, 'family': bfamily, 'linear_keys': sorted(sel_keys)}
            scales = [0.25, 0.5]

            # 1) Reference eager per-sample forward/backward (explicit 4D causal mask on full_attention)
            modulefit._set_block_attn_impl(blk_mod, 'eager')
            ref_totals = torch.zeros(2, dtype=torch.float64)
            ref_grads = [torch.zeros_like(p, dtype=torch.float32) for p in p_list]
            for exp_id, c_entry, y, w in cached_samples:
                h_r, kw_r = modulefit.prepare_block_kwargs(model, blk_desc, c_entry, 'cpu', fast_causal_none=False)
                out_r = modulefit.output_tensor(blk_mod(h_r, **kw_r))
                err_r = (out_r.float() - y.float()).square().mean(dim=-1).reshape(-1) @ w
                ref_totals[exp_id] += err_r.detach().double()
                gs = torch.autograd.grad(err_r * scales[exp_id], p_tuple)
                for rg, g in zip(ref_grads, gs):
                    rg.add_(g.float())

            # 2) Fast SDPA + attention_mask=None + packed sequence groups (precomputed pre-norm + packed post-norm MLP)
            impl, fast_none = modulefit.configure_fast_block_attention([model], ['cpu'], blk_desc, cached_samples[0][1])
            if bfamily == 'vision' or getattr(blk_mod, 'layer_type', getattr(blk_mod, 'block_type', None)) == 'full_attention':
                self.assertEqual((impl, fast_none), ('sdpa', True))
            fast_items = []
            for exp_id, c_entry, y, w in cached_samples:
                h_f, kw_f = modulefit.prepare_block_kwargs(model, blk_desc, c_entry, 'cpu')
                if bfamily == 'language' and getattr(blk_mod, 'layer_type', getattr(blk_mod, 'block_type', None)) == 'full_attention':
                    self.assertIsNone(kw_f['attention_mask'])
                fast_items.append({'expert': exp_id, 'x': h_f, 'kw': kw_f, 'y': y, 'w': w})

            groups, fb_mode = modulefit.build_packed_sequence_groups(
                blk_mod, fast_items, scales,
                stage_name='block', submodule_path=bname, selected_keys=sel_keys,
                device='cpu', pack_target_tokens=16, pack_max_seqs=2,
            )
            self.assertEqual(fb_mode, 'language_block' if bfamily == 'language' else 'vision_block')
            self.assertEqual(len(groups), 2)

            total_numel = sum(p.numel() for p in p_list)
            grad_flat = torch.zeros((total_numel,), dtype=torch.float32)
            grad_views = []
            off = 0
            for p in p_list:
                grad_views.append(grad_flat.narrow(0, off, p.numel()).view_as(p))
                off += p.numel()

            fast_totals = modulefit.eval_packed_or_ffn_shard(
                blk_mod, p_tuple, grad_flat, grad_views, groups, scales, 2,
                sequence_mode=True, fast_block_mode=fb_mode, token_chunk=65536, train=True, device='cpu',
            )
            torch.testing.assert_close(fast_totals, ref_totals, rtol=1e-5, atol=1e-6)
            for fg, rg in zip(grad_views, ref_grads):
                torch.testing.assert_close(fg, rg, rtol=1e-5, atol=1e-6)
            for p in p_list:
                p.requires_grad_(False)

    def test_cli_dry_run_both_presets(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td).resolve()
            da = td / 'a.jsonl'
            db = td / 'b.jsonl'
            da.write_text('{}\n' * 256, encoding='utf-8')
            db.write_text('{}\n' * 256, encoding='utf-8')
            for preset_name, expected_blocks in (
                ('with-vision', ['model.visual.blocks.*', 'model.visual.merger', 'model.language_model.layers.*']),
                ('without-vision', ['model.language_model.layers.*']),
            ):
                cmd = [
                    sys.executable, '-B', str(ROOT / 'scripts/merge.py'),
                    '--baseline', 'modulefit',
                    '--parameter-scope', preset_name,
                    '--base', f'{td}/base',
                    '--expert', f'a={td}/a',
                    '--expert', f'b={td}/b',
                    '--dataset', f'a={da}',
                    '--dataset', f'b={db}',
                    '--gpus', '0,1',
                    '--output', f'{td}/mf-{preset_name}/model',
                    '--dry-run',
                ]
                out = json.loads(subprocess.check_output(cmd, cwd=ROOT, text=True))
                self.assertEqual(out['baseline'], 'modulefit')
                self.assertEqual(out['parameter_scope']['modulefit_blocks'], expected_blocks)
                self.assertEqual(out['parameter_scope']['modulefit_stages'], ['linear', 'attention', 'ffn', 'block'])

                plan_cmd = [
                    sys.executable, '-B', str(ROOT / 'core/baseline.py'), 'plan',
                    '--method', 'modulefit', '--parameter-scope', preset_name,
                    '--base', f'{td}/base', '--expert', f'a={td}/a', '--expert', f'b={td}/b',
                    '--data', f'a={da}', '--data', f'b={db}', '--gpus', '0,1',
                    '--output', f'{td}/mf-{preset_name}/model',
                ]
                plan_lines = [json.loads(ln) for ln in subprocess.check_output(plan_cmd, cwd=ROOT, text=True).splitlines() if ln.strip()]
                plan_ev = next(x for x in plan_lines if x['event'] == 'PLAN_ONLY_NO_WRITES')
                self.assertEqual(plan_ev['settings']['modulefit']['steps'], 100)
                self.assertEqual(plan_ev['settings']['modulefit']['lr_decay_every'], 100)
                self.assertEqual(plan_ev['settings']['modulefit']['token_chunk'], 65536)
                self.assertNotIn('linear_lr', plan_ev['settings']['modulefit'])

    def test_vision_merger_language_pipeline_and_multilane_resume(self):
        import transformers
        from transformers import AutoConfig, Qwen3_5Config  # ensure _LazyModule installed in sys.modules
        _ = sys.modules['transformers'].__version__
        with tempfile.TemporaryDirectory() as td, patch.object(sys.modules['transformers'], '__version__', '5.5.4'):
            root = Path(td).resolve()
            cfg, fix, paths = _tiny_qwen_fixture(root, steps=2)

            # 1) End-to-end with-vision: visual.blocks.0 + visual.merger + language_model.layers.0..1 + CatBal lm_head
            pol_wv = scope.preset('with-vision', 'modulefit')
            cfg_wv = dict(cfg, export_name='merged-wv', parameter_scope_policy=pol_wv)
            cfg_wv_path = root / 'cfg_wv.json'
            engine.write(cfg_wv_path, cfg_wv)
            run_wv = root / 'run_wv'
            engine.prepare(cfg_wv_path, 'modulefit', run_wv, fixture=fix)
            doc_rep = engine.doctor(run_wv, 'cpu')
            doc_mf_blocks = [c['block']['name'] for c in doc_rep['cases'] if 'modulefit_doctor' in c]
            self.assertEqual(
                doc_mf_blocks,
                ['model.visual.blocks.0', 'model.visual.merger', 'model.language_model.layers.0'],
            )
            engine.merge(run_wv, 'cpu')
            ver_wv = engine.verify(run_wv)
            self.assertEqual(ver_wv['method'], 'modulefit')
            engine.smoke(run_wv, 'cpu')

            state_wv = engine.load_run(run_wv, sources=False)
            mf_blocks = [b for b in state_wv['blocks'] if modulefit.is_modulefit_block(b, pol_wv)]
            self.assertEqual(
                [b['name'] for b in mf_blocks],
                [
                    'model.visual.blocks.0',
                    'model.visual.merger',
                    'model.language_model.layers.0',
                    'model.language_model.layers.1',
                ],
            )
            expected_subcounts = {
                'model.visual.blocks.0': (4, {1, 2, 3, 4}),
                'model.visual.merger': (2, {1, 2}),
                'model.language_model.layers.0': (8, {1, 2, 3, 4}),
                'model.language_model.layers.1': (7, {1, 2, 3, 4}),
            }
            for mb in mf_blocks:
                _, receipt = engine.checked_block(run_wv, state_wv, mb)
                self.assertNotIn('regmean_init', receipt['metrics'])
                mf_metrics = receipt['metrics']['modulefit']
                self.assertEqual(mf_metrics['linear']['solver'], 'catbal_native_regmean_plusplus')
                exp_cnt, exp_lvls = expected_subcounts[mb['name']]
                sublayers = mf_metrics['linear']['sublayers']
                self.assertEqual(len(sublayers), exp_cnt)
                self.assertEqual({v['level'] for v in sublayers.values()}, exp_lvls)
                for sr_info in sublayers.values():
                    self.assertLess(sr_info['kkt_rel_residual'], 1e-8)
                    self.assertLessEqual(sr_info['final_mean_loss'], sr_info['initial_mean_loss'] + 1e-6)
                if mb['family'] == 'merger':
                    self.assertEqual(mf_metrics['attention'].get('skipped'), 'no_attention_submodule')
                    active_grad_stages = ('ffn', 'block')
                else:
                    active_grad_stages = ('attention', 'ffn', 'block')
                for stg in active_grad_stages:
                    self.assertLess(mf_metrics[stg]['final_mean_loss'], mf_metrics[stg]['initial_mean_loss'])
                prog = mf_metrics['block_progression']
                for node in ('before_opt', 'after_linear', 'after_attn_ffn', 'after_block'):
                    self.assertIsNotNone(prog[node], node)
                self.assertLess(prog['after_block']['mean_loss'], prog['before_opt']['mean_loss'])

            head_block = next(b for b in state_wv['blocks'] if b['linear_keys'] == ['lm_head.weight'])
            _, head_rec = engine.checked_block(run_wv, state_wv, head_block)
            self.assertEqual(head_rec['metrics']['lm_head.weight']['gram_mode'], 'catbal_prompt_class_equal')

            # 2) Multi-lane (2 replicas) with mid-run crash/resume matches single-lane engine.merge across all blocks
            run_par = root / 'run_par'
            cfg_par = dict(cfg_wv, export_name='merged-par')
            cfg_par_path = root / 'cfg_par.json'
            engine.write(cfg_par_path, cfg_par)
            state_par = engine.prepare(cfg_par_path, 'modulefit', run_par, fixture=fix)
            engine.doctor(run_par, 'cpu')
            readers_par = [Checkpoint(paths[r]) for r in ('base', 'perception', 'ocr')]
            pool1 = parallel.Replicas(cfg_par, ['cpu', 'cpu'])
            try:
                self.assertFalse(parallel.run_blocks(run_par, state_par, pool1, readers_par, limit=3))
            finally:
                pool1.close()
            pool2 = parallel.Replicas(cfg_par, ['cpu', 'cpu'])
            try:
                self.assertTrue(parallel.run_blocks(run_par, state_par, pool2, readers_par))
            finally:
                pool2.close()
            engine.export(run_par, state_par, readers_par)
            out_wv = Checkpoint(root / 'merged-wv')
            out_par = Checkpoint(root / 'merged-par')
            for key in out_wv.specs:
                torch.testing.assert_close(out_wv.get(key).float(), out_par.get(key).float(), rtol=1.6e-2, atol=1e-2)

            # 3) Real 2-process torchrun (`WORLD_SIZE=2`, Gloo) with P2P redistribution + mid-run resume + export
            run_dist = root / 'run_dist'
            cfg_dist = dict(cfg_wv, export_name='merged-dist')
            cfg_dist_path = root / 'cfg_dist.json'
            engine.write(cfg_dist_path, cfg_dist)
            engine.prepare(cfg_dist_path, 'modulefit', run_dist, fixture=fix)
            engine.doctor(run_dist, 'cpu')

            runner_py = root / 'dist_worker_entry.py'
            runner_py.write_text(
                "import sys, transformers\n"
                "from transformers import AutoConfig, Qwen3_5Config\n"
                "_ = sys.modules['transformers'].__version__\n"
                "sys.modules['transformers'].__version__ = '5.5.4'\n"
                "from smb.modulefit_dist import main\n"
                "main()\n",
                encoding='utf-8',
            )
            env = dict(os.environ)
            env['PYTHONPATH'] = os.pathsep.join([str(ROOT / 'backends/smb'), str(ROOT)])

            def _launch_torchrun(extra_args):
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                    sock.bind(('127.0.0.1', 0))
                    port = sock.getsockname()[1]
                res_json = root / 'dist_res.json'
                res_json.unlink(missing_ok=True)
                cmd = [
                    sys.executable, '-B', '-m', 'torch.distributed.run',
                    '--nnodes=1', '--nproc-per-node=2',
                    '--rdzv-backend=c10d', f'--rdzv-endpoint=127.0.0.1:{port}',
                    str(runner_py),
                    '--state-dir', str(run_dist),
                    '--devices', 'cpu,cpu',
                    '--export-final',
                    '--result-json', str(res_json),
                    *extra_args,
                ]
                subprocess.run(cmd, cwd=ROOT / 'backends/smb', env=env, check=True)
                return json.loads(res_json.read_text(encoding='utf-8'))

            partial_res = _launch_torchrun(['--block-limit', '3'])
            self.assertEqual(partial_res['status'], 'PARTIAL_BLOCK_RUN_NOT_EXPORTED')
            final_res = _launch_torchrun([])
            self.assertEqual(final_res['method'], 'modulefit')
            par_rt = json.loads((run_dist / 'parallel-runtime.json').read_text(encoding='utf-8'))
            self.assertEqual(par_rt['mode'], 'torchrun_multiprocess_gloo_balanced')
            self.assertEqual(par_rt['world_size'], 2)
            engine.verify(run_dist)
            engine.smoke(run_dist, 'cpu')
            out_dist = Checkpoint(root / 'merged-dist')
            for key in out_wv.specs:
                torch.testing.assert_close(out_wv.get(key).float(), out_dist.get(key).float(), rtol=1.6e-2, atol=1e-2)

            # 4) End-to-end without-vision: visual weights stay bit-identical to Base, language layers run ModuleFit
            pol_wov = scope.preset('without-vision', 'modulefit')
            cfg_wov = dict(cfg, export_name='merged-wov', parameter_scope_policy=pol_wov)
            cfg_wov_path = root / 'cfg_wov.json'
            engine.write(cfg_wov_path, cfg_wov)
            run_wov = root / 'run_wov'
            engine.prepare(cfg_wov_path, 'modulefit', run_wov, fixture=fix)
            engine.doctor(run_wov, 'cpu')
            engine.merge(run_wov, 'cpu')
            engine.verify(run_wov)
            out_wov = Checkpoint(root / 'merged-wov')
            base_ckpt = Checkpoint(paths['base'])
            for key in base_ckpt.specs:
                if key.startswith('model.visual.'):
                    self.assertTrue(torch.equal(out_wov.get(key), base_ckpt.get(key)), key)


            # 5) End-to-end --visual-policy exclude_text_only:
            #    (a) Stage-2 scenario: 'perception' is text-only (0 images), 'ocr' has images ->
            #        every model.visual.* tensor (2D Linears, pos_embed, patch_embed, 1D norms/biases)
            #        must be 100% bit-identical to 'ocr', in BOTH single-lane and 2-process torchrun!
            #    (b) Stage-1a scenario: both experts are text-only (0 images) ->
            #        every model.visual.* tensor must be 100% bit-identical to Base!
            rows_orig, vals_orig = fix
            rows_s2, vals_s2 = [], {}
            for r in rows_orig:
                rid = r['id']
                if r['role'] == 'perception':
                    rows_s2.append(dict(r, images=[], image_sha256={}))
                    text_ids = torch.tensor([[1, 7, 8, 9, 10, 2]], dtype=torch.long)
                    vals_s2[rid] = {'input_ids': text_ids, 'attention_mask': torch.ones_like(text_ids)}
                else:
                    rows_s2.append(dict(r))
                    vals_s2[rid] = vals_orig[rid]
            fix_s2 = (rows_s2, vals_s2)

            cfg_s2 = dict(cfg_wv, export_name='merged-s2', visual_policy='exclude_text_only')
            cfg_s2_path = root / 'cfg_s2.json'
            engine.write(cfg_s2_path, cfg_s2)
            run_s2 = root / 'run_s2'
            engine.prepare(cfg_s2_path, 'modulefit', run_s2, fixture=fix_s2)
            engine.doctor(run_s2, 'cpu')
            engine.merge(run_s2, 'cpu')
            engine.verify(run_s2)
            out_s2 = Checkpoint(root / 'merged-s2')
            ocr_ckpt = Checkpoint(paths['ocr'])
            for key in ocr_ckpt.specs:
                if key.startswith('model.visual.'):
                    self.assertTrue(torch.equal(out_s2.get(key), ocr_ckpt.get(key)), f'single-lane visual drift: {key}')
            s2_manifest = json.loads((root / 'merged-s2/merge_manifest.json').read_text(encoding='utf-8'))
            self.assertEqual(s2_manifest['visual_policy'], 'exclude_text_only')
            self.assertTrue(s2_manifest['roles']['perception']['visual_excluded'])
            self.assertFalse(s2_manifest['roles']['ocr']['visual_excluded'])

            # Same Stage-2 scenario under 2-process torchrun (`smb.modulefit_dist`)
            cfg_s2_dist = dict(cfg_s2, export_name='merged-s2-dist')
            cfg_s2_dist_path = root / 'cfg_s2_dist.json'
            engine.write(cfg_s2_dist_path, cfg_s2_dist)
            run_s2_dist = root / 'run_s2_dist'
            engine.prepare(cfg_s2_dist_path, 'modulefit', run_s2_dist, fixture=fix_s2)
            engine.doctor(run_s2_dist, 'cpu')
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.bind(('127.0.0.1', 0))
                port_s2 = sock.getsockname()[1]
            res_s2_json = root / 'dist_s2_res.json'
            subprocess.run([
                sys.executable, '-B', '-m', 'torch.distributed.run',
                '--nnodes=1', '--nproc-per-node=2',
                '--rdzv-backend=c10d', f'--rdzv-endpoint=127.0.0.1:{port_s2}',
                str(runner_py),
                '--state-dir', str(run_s2_dist),
                '--devices', 'cpu,cpu',
                '--export-final',
                '--result-json', str(res_s2_json),
            ], cwd=ROOT / 'backends/smb', env=env, check=True)
            engine.verify(run_s2_dist)
            out_s2_dist = Checkpoint(root / 'merged-s2-dist')
            for key in ocr_ckpt.specs:
                if key.startswith('model.visual.'):
                    self.assertTrue(torch.equal(out_s2_dist.get(key), ocr_ckpt.get(key)), f'torchrun visual drift: {key}')
                else:
                    torch.testing.assert_close(out_s2.get(key).float(), out_s2_dist.get(key).float(), rtol=2e-2, atol=2e-2)

            # Stage-1a scenario: 0 image experts under exclude_text_only -> freezes visual.* to Base
            rows_s1a, vals_s1a = [], {}
            for idx_r, r in enumerate(rows_orig):
                rid = r['id']
                rows_s1a.append(dict(r, images=[], image_sha256={}))
                t_ids = torch.tensor([[1, 5 + idx_r, 8, 9, 2]], dtype=torch.long)
                vals_s1a[rid] = {'input_ids': t_ids, 'attention_mask': torch.ones_like(t_ids)}
            cfg_s1a = dict(cfg_wv, export_name='merged-s1a', visual_policy='exclude_text_only')
            cfg_s1a_path = root / 'cfg_s1a.json'
            engine.write(cfg_s1a_path, cfg_s1a)
            run_s1a = root / 'run_s1a'
            st_s1a = engine.prepare(cfg_s1a_path, 'modulefit', run_s1a, fixture=(rows_s1a, vals_s1a))
            self.assertFalse(any(b['family'] in ('vision', 'merger') for b in st_s1a['blocks']))
            engine.doctor(run_s1a, 'cpu')
            engine.merge(run_s1a, 'cpu')
            engine.verify(run_s1a)
            out_s1a = Checkpoint(root / 'merged-s1a')
            for key in base_ckpt.specs:
                if key.startswith('model.visual.'):
                    self.assertTrue(torch.equal(out_s1a.get(key), base_ckpt.get(key)), f's1a base visual drift: {key}')


if __name__ == '__main__':
    unittest.main()
