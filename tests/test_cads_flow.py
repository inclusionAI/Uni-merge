"""Unit & tiny-Qwen3.5 E2E tests for CADS-Flow (cads-flow & cads-flow-irls)."""
from __future__ import annotations
import copy, json, os, subprocess, sys, tempfile, unittest
from contextlib import redirect_stdout
import hashlib
import io
from pathlib import Path
import shutil
from types import SimpleNamespace
from unittest.mock import patch
import torch
from PIL import Image
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / 'backends/smb'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from core import parameter_scope as scope
from core.checkpoint_audit.checkpoints import Checkpoint
from smb import adapter, cads_flow, engine, parallel
from smb.data import sample_source
from smb.kernels import Moments
try:
    import transformers
    from transformers import AutoConfig, Qwen3_5Config, Qwen3_5ForConditionalGeneration  # noqa: F401
    _ = sys.modules['transformers'].__version__
    _HAS_QWEN = True
except Exception:
    _HAS_QWEN = False
requires_qwen = unittest.skipUnless(_HAS_QWEN, 'Qwen3_5ForConditionalGeneration unavailable')


def _fixture(root: Path):
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
    torch.manual_seed(2027)
    qcfg = Qwen3_5Config(
        image_token_id=60, vision_start_token_id=61, vision_end_token_id=62, video_token_id=59,
        text_config={
            'vocab_size': 64, 'hidden_size': 32, 'intermediate_size': 64, 'num_hidden_layers': 2,
            'num_attention_heads': 2, 'num_key_value_heads': 1, 'head_dim': 16,
            'layer_types': ['linear_attention', 'full_attention'], 'linear_conv_kernel_dim': 4,
            'linear_key_head_dim': 8, 'linear_value_head_dim': 8, 'linear_num_key_heads': 2,
            'linear_num_value_heads': 2, 'max_position_embeddings': 128, 'partial_rotary_factor': 1.0,
            'bos_token_id': 1, 'eos_token_id': 2, 'pad_token_id': 0,
            'rope_parameters': {'rope_type': 'default', 'rope_theta': 10000.0, 'mrope_section': [2, 3, 3],
                                'mrope_interleaved': True, 'partial_rotary_factor': 1.0},
        },
        vision_config={
            'depth': 1, 'hidden_size': 16, 'intermediate_size': 32, 'num_heads': 2,
            'out_hidden_size': 32, 'patch_size': 2, 'temporal_patch_size': 1,
            'spatial_merge_size': 2, 'num_position_embeddings': 16,
        },
    )
    bm = Qwen3_5ForConditionalGeneration(qcfg).to(torch.bfloat16).eval()
    paths = {}
    for idx, role in enumerate(('base', 'ocr', 'gui')):
        m = copy.deepcopy(bm)
        if idx > 0:
            with torch.no_grad():
                for p in m.parameters():
                    if p.is_floating_point():
                        p.add_((torch.randn_like(p) * 0.04 * idx).to(p.dtype))
        d = root / role; d.mkdir()
        m.config.architectures = ['Qwen3_5ForConditionalGeneration']
        m.config.save_pretrained(d); m.generation_config.save_pretrained(d)
        save_file({k: v.detach().contiguous() for k, v in m.state_dict().items()}, str(d / 'model.safetensors'))
        paths[role] = d
    rows, vals = [], {}
    for idx, role in enumerate(('ocr', 'gui')):
        ip = root / f'{role}.png'
        Image.new('RGB', (8, 8), (idx * 30 + 15, 40, 20)).save(ip)
        isha = engine.sha(ip)
        for s_idx in range(2):
            rid = f'{role}_{s_idx}'
            rows.append({'id': rid, 'role': role, 'images': [str(ip)], 'image_sha256': {str(ip): isha}, 'reference_answer_consumed': False})
            ids = torch.tensor([[1, 61, 60, 60, 60, 60, 62, 5 + s_idx, 9 + idx, 2]], dtype=torch.long)
            vals[rid] = {'input_ids': ids, 'attention_mask': torch.ones_like(ids), 'mm_token_type_ids': (ids == 60).long(),
                         'pixel_values': torch.randn(16, 12), 'image_grid_thw': torch.tensor([[1, 4, 4]], dtype=torch.long)}
    return paths, rows, vals


def _cfg(paths, method, pol, root):
    sa, sb = root / 'ocr.jsonl', root / 'gui.jsonl'
    for s in (sa, sb):
        if not s.exists(): s.write_text('{}\n')
    c = {
        'schema_version': 1, 'base_path': str(paths['base']),
        'experts': [{'id': 'ocr', 'role': 'ocr', 'path': str(paths['ocr'])}, {'id': 'gui', 'role': 'gui', 'path': str(paths['gui'])}],
        'compatibility': None, 'scope': 'e0_full_vlm_matched', 'base_provenance': 'unit test',
        'training_sources': {'ocr': str(sa), 'gui': str(sb)}, 'seed': 42, 'samples_per_domain': 2, 'sampling_pool_per_domain': 2,
        'parameter_scope_policy': pol,
        'settings': {'dtype': 'bfloat16', 'attention': 'eager', 'max_pixels': 1024, 'max_input_tokens': 64, 'cpu_threads': 1,
                     'esm_scale': 1.0, 'regmean_alpha': 0.3, 'esm_variant': 'pinned_cvpr_vit_static',
                     'input_mode': 'image_question_only', 'unsupported_selected_rule': 'mean_delta',
                     'cads_flow': cads_flow.default_settings(method)},
    }
    p = root / f'cfg_{method}_{"wov" if pol["exclude_regex"] else "wv"}.json'
    p.write_text(json.dumps(c, indent=2))
    return p


class TestCADSFlow(unittest.TestCase):
    def test_kernel_invariants(self):
        torch.manual_seed(7)
        base = torch.randn(16, 24, dtype=torch.bfloat16)
        weights = [(base.float() + torch.randn(16, 24) * s).to(torch.bfloat16) for s in (0.05, 0.70, 1.30, 1.15)]
        grams = [(lambda x: x.T @ x)(torch.randn(12, 24)) for _ in range(4)]
        for method in ('cads-flow', 'cads-flow-irls'):
            w1, i1 = cads_flow.solve_cads_flow_layer(base, weights, grams, method=method)
            w2, _ = cads_flow.solve_cads_flow_layer(base, weights, grams, method=method)
            self.assertEqual(w1.dtype, torch.bfloat16)
            self.assertTrue(torch.isfinite(w1.float()).all() and torch.equal(w1, w2))
            self.assertAlmostEqual(sum(i1['weights']) / 4.0, 1.0, places=5)
            wz, iz = cads_flow.solve_cads_flow_layer(base, [base, base], grams[:2], method=method)
            self.assertTrue(iz['zero_delta'] and torch.equal(wz, base))
            wd, idg = cads_flow.solve_cads_flow_layer(base, weights[:2], [torch.zeros(24, 24), grams[1]], method=method)
            self.assertTrue(torch.isfinite(wd.float()).all() and idg['alphas'][0] == 0.0)

    def test_cli_dry_run(self):
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td); da, db = tp / 'a.jsonl', tp / 'b.jsonl'
            da.write_text('{}\n'*256); db.write_text('{}\n'*256)
            for flag, want in (('cads-flow', 'cads-flow'), ('cads-flow-irls', 'cads-flow-irls'), ('calibflow', 'calibflow')):
                for sc in ('with-vision', 'without-vision'):
                    cmd = [sys.executable, '-B', str(ROOT / 'scripts/merge.py'), '--baseline', flag, '--base', '/models/base',
                           '--expert', 'a=/models/a', '--expert', 'b=/models/b', '--dataset', f'a={da}', '--dataset', f'b={db}',
                           '--parameter-scope', sc, '--gpus', '0', '--output', str(tp / f'o_{flag}_{sc}/model'), '--dry-run']
                    out = json.loads(subprocess.check_output(cmd, cwd=ROOT, text=True))
                    self.assertEqual(out['baseline'], want)
                    self.assertEqual(out['parameter_scope']['baseline'], want)

    @requires_qwen
    def test_tiny_qwen_e2e_and_without_vision(self):
        with tempfile.TemporaryDirectory() as td, patch.object(sys.modules['transformers'], '__version__', '5.5.4'):
            root = Path(td).resolve(); paths, rows, vals = _fixture(root); fix = (rows, vals)
            base_ck = Checkpoint(paths['base'])
            for method in ('cads-flow', 'cads-flow-irls'):
                cwv = _cfg(paths, method, scope.preset('with-vision', method), root)
                rs, rp = root / f'rs_{method}', root / f'rp_{method}'
                engine.prepare(cwv, method, rs, fixture=fix); engine.doctor(rs, 'cpu')
                self.assertEqual(engine.merge(rs, 'cpu')['method'], method)
                st_p = engine.prepare(cwv, method, rp, fixture=fix); engine.doctor(rp, 'cpu')
                pool = parallel.Replicas(st_p['config'], ['cpu', 'cpu'])
                try:
                    self.assertTrue(parallel.run_blocks(rp, st_p, pool, engine.load_inputs(st_p['config'])))
                finally:
                    pool.close()
                self.assertEqual(engine.export(rp, st_p, engine.load_inputs(st_p['config']))['method'], method)
                cs, cp = Checkpoint(engine.model_path(rs)), Checkpoint(engine.model_path(rp))
                for k in cs.specs:
                    self.assertTrue(torch.equal(cs.get(k), cp.get(k)), f'{method} parity mismatch {k}')
                cwov = _cfg(paths, method, scope.preset('without-vision', method), root)
                rwov = root / f'rwov_{method}'
                engine.prepare(cwov, method, rwov, fixture=fix); engine.doctor(rwov, 'cpu'); engine.merge(rwov, 'cpu')
                cw = Checkpoint(engine.model_path(rwov))
                for k in [k for k in base_ck.specs if k.startswith('model.visual.')]:
                    self.assertTrue(torch.equal(cw.get(k), base_ck.get(k)), f'{method} drifted {k}')



class EstimatorTests(unittest.TestCase):
    def test_prompt_trace_and_pooled_ablation(self):
        for mode, diag, count in [('paper_prompt_norm', [.5, .5], 33), ('pooled_all_token', [.01, .99], 100)]:
            collector = Moments(2, 'cpu', gram_mode=mode)
            collector.add(torch.tensor([[[1., 0.]]]))
            collector.add(torch.tensor([0., 1.]).expand(1, 99, 2))
            self.assertEqual((collector.count, collector.prompt_count), (count, 2))
            torch.testing.assert_close(collector.mean(), torch.diag(torch.tensor(diag)))

    def test_floor_positions_ignore_zero_prompts(self):
        collector = Moments(2, 'cpu', 'paper_prompt_norm', 3)
        collector.add(torch.zeros(1, 12, 2))
        x = torch.arange(20).view(1, 10, 2).bfloat16()
        collector.add(x)
        chosen = x[0, [0, 3, 6]].float()
        gram = chosen.T @ chosen
        self.assertEqual((collector.count, collector.prompt_count), (3, 1))
        torch.testing.assert_close(collector.mean(), gram / gram.trace())

    def test_inactive_experts_do_not_change_time_or_weight_normalization(self):
        zero, identity = torch.zeros(2, 2), torch.eye(2)
        for method in cads_flow.METHODS:
            weights = [identity, 3 * identity]
            expected, _ = cads_flow.solve_cads_flow_layer(zero, weights, [identity] * 2, method=method)
            for tiny in (zero, torch.diag(torch.tensor([1e-6, 0.]))):
                result, stats = cads_flow.solve_cads_flow_layer(
                    zero, weights + [tiny], [identity, identity, zero], method=method)
                self.assertTrue(torch.equal(result, expected))
                self.assertEqual(stats['k_eff'], 2)
                self.assertEqual(stats['t_eff'], 2.5)
                self.assertAlmostEqual(sum(stats['weights']), 2.)
            result, stats = cads_flow.solve_cads_flow_layer(zero, [identity, zero], [zero, identity], method=method)
            self.assertEqual(stats['k_eff'], 2)
            self.assertLess(result.norm(), identity.norm())
            result, stats = cads_flow.solve_cads_flow_layer(zero, [zero], [zero], method=method)
            self.assertTrue(torch.equal(result, zero))
            self.assertEqual(stats['k_eff'], 0)

    def test_spectral_flow_against_augmented_exponential(self):
        gen = torch.Generator().manual_seed(6)
        x = torch.randn(3, 7, generator=gen)
        h = x.T @ x
        rhs = torch.randn(5, 3, generator=gen) @ x
        initial = torch.randn(5, 7, generator=gen)
        aug = torch.zeros(12, 12, dtype=torch.float64)
        aug[:7, :7], aug[7:, :7] = -h, rhs
        expected = torch.cat((initial.double(), torch.eye(5)), dim=1) @ torch.matrix_exp(1.75 * aug)
        actual, _ = cads_flow.spectral_flow(h, rhs, initial, 1.75)
        torch.testing.assert_close(actual.double(), expected[:, :7], atol=5e-6, rtol=1e-5)

    def test_plan_options(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / 'dataset.jsonl'
            data.write_text('{}\n')
            cmd = [sys.executable, '-B', str(ROOT / 'core/baseline.py'), 'plan', '--method', 'cads-flow-irls',
                   '--base', '/models/base', '--expert', 'a=/models/a', '--expert', 'b=/models/b',
                   '--data', f'a={data}', '--data', f'b={data}', '--output', '/plans/out/merged-model']
            def plan(*options):
                raw = subprocess.check_output([*cmd, *options], cwd=ROOT, text=True)
                return json.loads(raw.splitlines()[-1])
            defaults = plan()
            self.assertEqual(defaults['settings']['cads_flow'], cads_flow.default_settings('cads-flow-irls'))
            self.assertEqual(defaults['request']['sample_seed_mode'], 'role_hash')
            variant = plan('--cads-anchor-model', '/models/wudi', '--cads-visual-policy', 'weight_only',
                           '--cads-max-positions', '11', '--cads-gram-mode', 'pooled_all_token')
            options = variant['settings']['cads_flow']
            self.assertEqual((options['anchor_mode'], options['anchor_model']), ('anchor', '/models/wudi'))
            self.assertEqual(options['max_positions_per_prompt'], 11)
            self.assertEqual(options['gram_mode'], 'pooled_all_token')
            self.assertEqual(options['visual_policy'], 'weight_only')
            top_vp = plan('--visual-policy', 'include_all')
            self.assertEqual(top_vp['request']['visual_policy'], 'include_all')
            mf_cmd = [sys.executable, '-B', str(ROOT / 'core/baseline.py'), 'plan', '--method', 'modulefit',
                      '--visual-policy', 'exclude_text_only',
                      '--base', '/models/base', '--expert', 'a=/models/a', '--expert', 'b=/models/b',
                      '--data', f'a={data}', '--data', f'b={data}', '--output', '/plans/out-mf/merged-model']
            mf_plan = json.loads(subprocess.check_output(mf_cmd, cwd=ROOT, text=True).splitlines()[-1])
            self.assertEqual(mf_plan['request']['visual_policy'], 'exclude_text_only')
            for bad in (['--cads-anchor-mode', 'anchor'], ['--cads-max-positions', '0'],
                        ['--cads-anchor-mode', 'expert_native', '--cads-anchor-model', '/models/wudi'],
                        ['--visual-policy', 'exclude_text_only', '--cads-visual-policy', 'freeze_base']):
                proc = subprocess.run([*cmd, *bad], capture_output=True)
                self.assertNotEqual(proc.returncode, 0)

    def test_prefix_audit_and_runtime_shape_guard(self):
        from core.checkpoint_audit.checkpoints import validate_pair
        model = torch.nn.Module()
        model.visual = torch.nn.Linear(2, 2, bias=False)
        model.proj = torch.nn.Linear(2, 2, bias=False)
        visual = model.visual.weight.detach().clone()
        spec = {'dtype': 'F32', 'shape': [2, 2]}
        base = SimpleNamespace(config={}, assets={}, specs={'visual.weight': spec, 'proj.weight': spec})
        expert = SimpleNamespace(root='expert', config={}, assets={}, specs={'proj.weight': spec},
                                 get=lambda key: torch.eye(2))
        validate_pair([base, expert], {'parameter_scope_policy': {'exclude_prefixes': ['visual.']}})
        with redirect_stdout(io.StringIO()):
            adapter.install_source(model, expert)
            adapter.install_source(model, expert, 'visual')
        self.assertTrue(torch.equal(model.visual.weight, visual))
        self.assertTrue(torch.equal(model.proj.weight, torch.eye(2)))
        expert.get = lambda key: torch.ones(1, 2)
        with self.assertRaisesRegex(ValueError, 'shape mismatch'):
            adapter.install_source(model, expert)

    def test_memory_gate_uses_replica_width_and_configured_floor(self):
        from core.resource_probe import cads_memory
        cfg = {'experts': [{}, {}], 'samples_per_domain': 16,
               'settings': {'max_input_tokens': 128, 'cads_flow': {}},
               'parameter_scope_policy': scope.preset('with-vision', 'cads-flow')}
        specs = {'model.language_model.layers.0.mlp.down_proj.weight': {'shape': [4096, 12288], 'dtype': 'BF16'},
                 'model.language_model.embed_tokens.weight': {'shape': [250000, 4096], 'dtype': 'BF16'}}
        reader = SimpleNamespace(specs=specs, config={'text_config': {'hidden_size': 4096}})
        with patch.dict(os.environ, SMB_MIN_FREE_GIB='23'), redirect_stdout(io.StringIO()):
            required, estimates = cads_memory(cfg, reader)
            self.assertEqual(estimates['widest_input'], 12288)
            self.assertEqual(estimates['replica_bytes'], 2 * 4096 * (12288 + 250000))
            self.assertEqual(required, 23 * 1024**3)
            with self.assertRaisesRegex(ValueError, 'need 23 GiB'):
                adapter.check_free_memory('cuda:0', required - 1, 2 * required)
            adapter.check_free_memory('cuda:0', required, 2 * required)


class _Block(torch.nn.Module):
    layer_type = 'linear_attention'

    def __init__(self, weight):
        super().__init__()
        self.proj = torch.nn.Linear(2, 2)
        self.proj.weight.data.copy_(weight)
        self.proj.bias.data.fill_(weight[0, 0])

    def forward(self, h, **kwargs):
        return self.proj(h)


class _Backbone(torch.nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.visual = torch.nn.Module()
        self.visual.blocks = torch.nn.ModuleList([_Block(weight)])
        self.visual.merger = _Block(weight)
        self.language_model = torch.nn.Module()
        self.language_model.layers = torch.nn.ModuleList([_Block(weight), _Block(weight)])

    def forward(self, input_ids, pixel_values=None, **kwargs):
        x = torch.nn.functional.one_hot(input_ids, 2).bfloat16()
        if pixel_values is not None:
            x = x + self.visual.merger(self.visual.blocks[0](pixel_values))
        for layer in self.language_model.layers:
            x = layer(x)
        return SimpleNamespace(last_hidden_state=x)


def _model(weight):
    model = torch.nn.Module()
    model.model = _Backbone(weight)
    return model.eval().requires_grad_(False)


class CalibrationPipeline(unittest.TestCase):
    """Real checkpoints, hooks, replay, receipts and export with a small CPU backbone."""
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.paths = {}
        for name, multiplier in [('base', .123456), ('ocr', 1.), ('gui', 3.), ('anchor', 5.)]:
            folder = self.root / name
            folder.mkdir()
            (folder / 'config.json').write_text('{}')
            weights = _model(multiplier * torch.eye(2)).state_dict()
            if name == 'anchor':
                weights['model.language_model.layers.0.proj.weight'][1, 0] = 5.
            save_file(weights, str(folder / 'model.safetensors'))
            self.paths[name] = folder
        from contextlib import ExitStack
        self._st=ExitStack()
        self.addCleanup(self._st.close)
        self._st.enter_context(patch.dict(os.environ))
        self._st.enter_context(redirect_stdout(io.StringIO()))
        self._st.enter_context(patch.object(engine.shutil, 'disk_usage', return_value=SimpleNamespace(free=2**40)))
        self._st.enter_context(patch.object(adapter, 'environment', return_value={'device_type': 'cpu'}))
        self._st.enter_context(patch.object(adapter, 'load_model',
                                       side_effect=lambda *_: _model(torch.eye(2)).bfloat16()))
        self._st.enter_context(patch.object(adapter, 'build_inventory',
            side_effect=lambda _, specs, tables: adapter.inventory(_model(torch.eye(2)), specs, tables)))

    def merge(self, policy, *, images=True, anchor=False, lanes=1, method='cads-flow'):
        root = self.root
        config = _cfg(self.paths, method, scope.preset('with-vision', method), root)
        cfg = json.loads(config.read_text())
        cfg.update(export_name='merged-model', parameter_scope_name='with-vision')
        opts = cfg['settings']['cads_flow']
        opts.update(visual_policy=policy, max_positions_per_prompt=1)
        if anchor:
            opts.update(anchor_mode='anchor', anchor_model=str(self.paths['anchor']))
        config.write_text(json.dumps(cfg))
        rows, values = [], {}
        for role in ('ocr', 'gui'):
            for i in range(2):
                sid = f'{role}_{i}'
                has_image = images and role == 'ocr' and i == 0
                rows.append({'id': sid, 'role': role, 'images': ['image'] if has_image else [], 'image_sha256': {}})
                values[sid] = {'input_ids': torch.tensor([[0, 1]]), 'attention_mask': torch.ones(1, 2)}
                if has_image:
                    values[sid].update(pixel_values=torch.ones(1, 2, 2), image_grid_thw=torch.ones(1, 3))
        run = root / f'run-{policy}-{images}-{anchor}-{lanes}' / 'state'
        state = engine.prepare(config, method, run, fixture=(rows, values))
        engine.doctor(run, 'cpu')
        if lanes == 1:
            engine.merge(run, 'cpu')
        else:
            readers = engine.load_inputs(cfg)
            pool = parallel.Replicas(cfg, ['cpu'] * lanes)
            try:
                self.assertFalse(parallel.run_blocks(run, state, pool, readers, limit=1))
                self.assertTrue(parallel.run_blocks(run, state, pool, readers))
            finally:
                pool.close()
            engine.export(run, state, readers)
        engine.verify(run)
        model = engine.model_path(run)
        shutil.rmtree(run)
        manifest = json.loads((model.parent / 'merge_manifest.json').read_text())
        self.assertEqual(manifest, json.loads((model / 'merge_manifest.json').read_text()))
        return Checkpoint(model), manifest

    def test_exclude_text_only_and_manifest(self):
        out, manifest = self.merge('exclude_text_only', lanes=3)
        ocr = Checkpoint(self.paths['ocr'])
        for key in out.specs:
            if key.startswith('model.visual.'):
                self.assertTrue(torch.equal(out.get(key), ocr.get(key)), key)
                if key.endswith('weight'):
                    stat = manifest['operator_statistics'][key]
                    self.assertEqual(stat['roles'], ['ocr'])
                    self.assertEqual(stat['cads_flow']['k_eff'], 1)
                    self.assertEqual(stat['cads_flow']['t_eff'], 5.)
        self.assertEqual(manifest['roles']['gui']['selected_ids'], ['gui_0', 'gui_1'])
        self.assertEqual(manifest['roles']['gui']['num_image_rows'], 0)
        self.assertTrue(manifest['roles']['gui']['visual_excluded'])
        self.assertEqual(manifest['roles']['ocr']['num_total_rows'], 2)
        self.assertEqual(manifest['roles']['ocr']['num_image_rows'], 1)
        self.assertEqual(manifest['roles']['ocr']['collected_prompts'], 6)
        self.assertEqual(manifest['roles']['ocr']['collected_tokens'], 6)
        self.assertEqual(manifest['cads_anchor_mode'], 'expert_native')
        self.assertEqual(manifest['cads_max_positions'], 1)
        self.assertEqual(manifest['action_counts'], {'operator': 4, 'mean_delta': 4})

    def test_freeze_and_no_images_preserve_exact_base_dtype(self):
        base = Checkpoint(self.paths['base'])
        for policy, images in [('freeze_vision', True), ('exclude_text_only', False)]:
            out, manifest = self.merge(policy, images=images)
            for key in out.specs:
                if key.startswith('model.visual.'):
                    self.assertEqual(out.specs[key]['dtype'], 'F32')
                    self.assertTrue(torch.equal(out.get(key), base.get(key)))
            self.assertEqual(manifest['action_counts']['copy_base'], 4)

    def test_weight_only_keeps_text_expert(self):
        out, manifest = self.merge('weight_only', method='cads-flow-irls')
        for prefix in ('model.visual.blocks.0', 'model.visual.merger'):
            stat = manifest['operator_statistics'][prefix + '.proj.weight']['cads_flow']
            self.assertEqual(stat['valid_grams'], [True, False])
            self.assertEqual(stat['k_eff'], 2)
            self.assertTrue(torch.equal(out.get(prefix + '.proj.bias'), torch.full((2,), 2.)))

    def test_frozen_anchor_replay_and_actual_expert_deltas(self):
        key = 'model.language_model.layers.1.proj.weight'
        base, a, b = [Checkpoint(self.paths[r]).get(key) for r in ('base', 'ocr', 'gui')]
        # The anchor's first layer maps [1,0] to [10,10] including its bias.
        # Native activations point along [2,1] for both experts.
        gram = torch.full((2, 2), 100.)
        expected, _ = cads_flow.solve_cads_flow_layer(base, [a, b], [gram, gram])
        native = torch.tensor([[4., 2.], [2., 1.]])
        native_result, _ = cads_flow.solve_cads_flow_layer(base, [a, b], [native, native])
        self.assertFalse(torch.equal(native_result, expected))
        for lanes in (1, 3):
            out, manifest = self.merge('freeze_vision', images=False, anchor=True, lanes=lanes)
            self.assertEqual(manifest['cads_anchor_mode'], 'anchor')
            self.assertEqual(manifest['cads_anchor_model'], str(self.paths['anchor']))
            self.assertTrue(torch.equal(out.get(key), expected))
            stat = manifest['operator_statistics'][key]['cads_flow']
            self.assertAlmostEqual(stat['d_init_norm'], float((a + b - 2 * base).norm()), places=5)
            self.assertNotEqual(stat['d_init_norm'], float((10 * torch.eye(2) - 2 * base).norm()))

    def test_nonempty_visual_missed_hook_raises(self):
        model = _model(torch.eye(2)).bfloat16()
        reader = Checkpoint(self.paths['ocr'])
        rows = [{'id': 'one', 'role': 'ocr', 'images': ['file']}]
        for family, name in [('vision', 'model.visual.blocks.0'), ('merger', 'model.visual.merger')]:
            block = {'family': family, 'name': name, 'linear_keys': [name + '.proj.weight']}
            with patch.object(adapter, 'replay', return_value={}), self.assertRaisesRegex(RuntimeError, 'no visual'):
                engine.collect(model, block, {'one': {}}, rows, reader, reader, 'cads-flow')


if __name__ == '__main__':
    unittest.main()
