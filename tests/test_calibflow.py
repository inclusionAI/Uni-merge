"""CPU numerical parity and verified frozen-carrier reuse, including replay gaps."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import io
import json
import math
import statistics
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

if __package__:
    from . import test_cads_flow as fixtures
else:
    import test_cads_flow as fixtures
ROOT, Checkpoint = fixtures.ROOT, fixtures.Checkpoint
adapter, cf, engine, parallel, scope = fixtures.adapter, fixtures.cads_flow, fixtures.engine, fixtures.parallel, fixtures.scope
requires_qwen = fixtures.requires_qwen
from smb import gram_cache
from smb.data import role_seed

class Solver(unittest.TestCase):
    def test_reference_fp32_and_bf16(self):
        # Two diagonal specialists share the same unit-trace Gram. With
        # reweighting disabled the flow has an independent scalar solution.
        eye = torch.eye(4)
        zero = torch.zeros_like(eye)
        weights = [eye, 2 * eye]
        for lam in (0., 1., 2.):
            cfg = dict(alpha_center=1., alpha_gain=0., alpha_max=1.,
                       lambda_gen=lam, general_data='general.jsonl', reweight_mode='none')
            initial = 3 * eye
            equilibrium = initial * (1 / (2 + lam))
            expected = equilibrium + (initial - equilibrium) * math.exp(-2.5)
            actual, diag = cf.solve_cads_flow_layer(zero, weights, [eye, eye], cfg,
                                                   method='calibflow', general_gram=eye)
            torch.testing.assert_close(actual, expected.bfloat16(), atol=1e-6, rtol=1e-5)
            self.assertEqual(diag['eff_lambda_gen'], lam)

    def test_two_pass_modes_against_scalar_reference(self):
        eye = torch.eye(4)
        specialists = [1., 2., 4.]
        lam = 1.
        initial = sum(specialists)

        def flow(weights):
            equilibrium = sum(w * delta for w, delta in zip(weights, specialists)) / (sum(weights) + lam)
            return equilibrium + (initial - equilibrium) * math.exp(-2.5)

        pilot = flow([1.] * len(specialists))
        residuals = [((pilot - delta) / delta) ** 2 for delta in specialists]
        logs = [math.log(max(r, 1e-12)) for r in residuals]
        center = statistics.median(logs)
        scale = max(0.25, 1.4826 * statistics.median(abs(log - center) for log in logs))
        for mode in ('smooth_tanh', 'hard_clip', 'none'):
            with self.subTest(mode=mode):
                if mode == 'smooth_tanh':
                    raw = [math.exp(math.log(1.26) * math.tanh((log - center) / scale / 2.))
                           for log in logs]
                elif mode == 'hard_clip':
                    raw = [max(0.84, min(1.26, math.exp(0.85 * (log - center)))) for log in logs]
                else:
                    raw = [1.] * len(specialists)
                expected_weights = [w / statistics.mean(raw) for w in raw]
                expected = (flow(expected_weights) * eye).bfloat16()
                actual, info = cf.solve_cads_flow_layer(torch.zeros_like(eye), [v * eye for v in specialists],
                    [eye] * len(specialists), dict(lambda_gen=lam, general_data='general.jsonl', reweight_mode=mode),
                    method='calibflow', general_gram=eye)
                torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(torch.tensor(info['weights']), torch.tensor(expected_weights),
                                           atol=1e-6, rtol=1e-5)

    def test_small_modes_extremes_and_nullspace(self):
        h = torch.diag(torch.tensor([0., 1.e-8, 1.]))
        initial = torch.ones(2, 3)
        out, _ = cf.spectral_flow(h, initial, initial, 2., mask_nullspace=True)
        self.assertTrue(torch.equal(out[:, 0], initial[:, 0]))
        self.assertTrue(torch.equal(out[:, 1], torch.full((2,), 3.)))
        weights, diag = cf.smooth_irls_weights([0., 1., 1., 1., 1.e300])
        self.assertEqual(diag['saturated_count'], 0)
        self.assertLess(diag['max_abs_tanh'], 1.)
        self.assertAlmostEqual(sum(weights), 5.)
        self.assertTrue(all(1. / 1.26 < w < 1.26 for w in diag['raw_weights']))
        self.assertGreater(cf.hard_clip_weights([0., 1., 1.e300])[1]['saturated_count'], 0)

    def test_zero_general_and_inactive_specialists(self):
        cfg = dict(mode='calibflow', lambda_gen=2., general_data='general.jsonl')
        eye, zero = torch.eye(2), torch.zeros(2, 2)
        for general in (None, zero, eye):
            _, info = cf.solve_cads_flow_layer(zero, [eye, zero, zero], [eye, eye, zero], cfg,
                                               general_gram=general)
            self.assertEqual(info['weights'], [1., 1., 0.])
            self.assertEqual(info['eff_lambda_gen'], 2. if general is eye else 0.)
            self.assertEqual(info['t_eff'], 1.25 if general is eye else 2.5)
            self.assertEqual(info['gen_energy_final'] is None, general is not eye)
        result, info = cf.solve_cads_flow_layer(zero, [eye], [eye], cfg, general_gram=eye)
        self.assertLess(result.norm(), eye.norm())
        self.assertLess(info['gen_damping_ratio'], 1.)

    def test_settings_validation(self):
        for bad in ({'lambda_gen': x} for x in (-1, float('nan'), float('inf'), 1)):
            with self.assertRaises(ValueError):
                cf.resolve_settings({'cads_flow': bad}, 'calibflow')
        for k, v in [('general_samples', True), ('general_samples', 0), ('general_samples', 1.5),
                     ('tau', 0), ('min_scale', -1), ('gamma_max', math.inf), ('reweight_mode', 'bad')]:
            with self.assertRaises(ValueError):
                cf.resolve_settings({'cads_flow': {k: v}}, 'calibflow')
        for method in ('cads-flow', 'cads-flow-irls'):
            with self.assertRaises(ValueError):
                cf.resolve_settings({'cads_flow': {'lambda_gen': 0}}, method)


class CachePipeline(unittest.TestCase):
    setUp = fixtures.CalibrationPipeline.setUp

    def config(self, lam, cache):
        path = fixtures._cfg(self.paths, 'calibflow', scope.preset('with-vision', 'calibflow'), self.root)
        cfg = engine.read(path)
        cfg['settings']['cads_flow'].update(lambda_gen=lam, general_data=str(self.root / 'general.jsonl'),
                                           general_samples=2, gram_cache_dir=str(cache) if cache else None)
        path.write_text(json.dumps(cfg))
        return path

    def merge_case(self, name, lam, cache, lanes=1, *, images=False, rename=False):
        path = self.config(lam, cache)
        cfg = engine.read(path)
        if rename:
            cfg['experts'][0].update(role='other', id='other')
            cfg['training_sources']['other'] = cfg['training_sources'].pop('ocr')
            path.write_text(json.dumps(cfg))
        rows, values = [], {}
        for idx, role in enumerate([cfg['experts'][0]['role'], 'gui', cf.GENERAL_ROLE]):
            for i in range(2):
                sid = f'{role}_{i}'
                image = idx == 0 or (idx == 2 and images and i == 1)
                rows.append(dict(id=sid, role=role, images=['img'] if image else [], image_sha256={}))
                values[sid] = dict(input_ids=torch.tensor([[i, idx % 2]]), attention_mask=torch.ones(1, 2))
                if image:
                    values[sid].update(pixel_values=torch.ones(1, 2, 2), image_grid_thw=torch.ones(1, 3))
        root = self.root / name
        state = engine.prepare(path, 'calibflow', root, fixture=(rows, values))
        self.assertEqual(len(state['sources']), 3)
        self.assertEqual(engine.visual_roles(cfg, rows), [cfg['experts'][0]['role']])
        readers = engine.load_inputs(state['config'])
        self.assertIs(engine.load_anchor(state['config'], readers[0]), readers[0])
        with patch.object(adapter, 'capture', wraps=adapter.capture) as capture, \
             patch.object(adapter, 'replay', wraps=adapter.replay) as replay:
            engine.doctor(root, 'cpu')
            if lanes == 1:
                engine.merge(root, 'cpu')
            else:
                pool = parallel.Replicas(state['config'], ['cpu'] * lanes)
                try:
                    self.assertTrue(parallel.run_blocks(root, state, pool, readers))
                finally:
                    pool.close()
                engine.export(root, state, readers)
        engine.verify(root)
        out = engine.model_path(root)
        manifest = engine.read(out / 'merge_manifest.json')
        summary = manifest['calibflow_summary']
        self.assertEqual(summary['total_saturated_count'], 0)
        self.assertEqual(summary['num_calibflow_operators'], 4)
        self.assertEqual(summary['lambda_gen'], lam)
        self.assertLess(summary['max_abs_tanh_overall'], 1.)
        for key, op in manifest['operator_statistics'].items():
            self.assertNotIn(cf.GENERAL_ROLE, op['roles'])
            self.assertEqual(op['cads_flow']['valid_general_gram'], images or 'visual' not in key)
        return Checkpoint(out), summary, (capture.call_count, replay.call_count), state

    def equal(self, a, b):
        for key in a.specs:
            self.assertTrue(torch.equal(a.get(key), b.get(key)), key)

    def test_serial_parallel_warm_and_cross_lambda(self):
        for lanes in (1, 3):
            cache = self.root / f'cache-{lanes}'
            def run(label, lam, directory=cache, **kw):
                return self.merge_case(f'{label}-{lanes}', lam, directory, lanes, images=lanes > 1, **kw)
            cold, stats, calls, _ = run('cold', 1.)
            self.assertGreater(stats['gram_cache_misses'], 0)
            self.assertTrue(all(calls))
            warm, stats, calls, _ = run('warm', 1., rename=True)
            self.equal(cold, warm)
            self.assertGreater(stats['gram_cache_hits'], 0)
            self.assertEqual(stats['gram_cache_misses'], 0)
            self.assertEqual(calls, (0, 0))
            changed, stats, calls, _ = run('changed', 2.)
            self.assertEqual(stats['gram_cache_misses'], 0)
            self.assertEqual(calls, (0, 0))
            reference, _, _, _ = run('reference', 2., None)
            self.equal(changed, reference)

    def test_partial_replay_concurrent_publication_and_corruption(self):
        cache = self.root / 'cache'
        cold, _, _, state = self.merge_case('cold', 1., cache)
        block = state['blocks'][-1]
        anchor = Checkpoint(self.paths['base'])
        entry = gram_cache.for_block(state, block, anchor)
        group = [r for r in state['samples'] if r['role'] == 'gui']
        self.assertNotEqual(entry.key(group), entry.key(group[::-1]))
        def key_for(settings, sources):
            other = dict(state, config=dict(state['config'], settings=settings), sources=sources)
            return gram_cache.for_block(other, block, anchor).key(group)
        settings, sources = state['config']['settings'], state['sources']
        changed = dict(settings, cads_flow=dict(settings['cads_flow'], max_positions_per_prompt=7))
        self.assertNotEqual(entry.key(group), key_for(changed, sources))
        self.assertNotEqual(entry.key(group), key_for(settings, [dict(sources[0], weight_sha256={'file': 'a'*64})]))
        self.assertEqual(entry.key(group), key_for(settings, [sources[0]]))
        self.assertEqual(key_for(settings, []), key_for(settings, []))
        data = entry.path(entry.key(group))
        stats = entry.load(group)
        data.with_suffix('.json').unlink()
        data.unlink()
        partial, counts, calls, _ = self.merge_case('partial', 1., cache, 3)
        self.assertEqual(counts['gram_cache_misses'], 1)
        self.assertEqual(calls, (2, 2))
        self.equal(cold, partial)
        data.with_suffix('.json').unlink()
        data.unlink()
        with ThreadPoolExecutor(4) as workers:
            list(workers.map(lambda _: entry.store(group, stats), range(8)))
        self.assertIsNotNone(entry.load(group))
        data.write_bytes(b'invalid')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            entry.load(group)

    def test_zero_curvature_general_hook(self):
        model = fixtures._model(torch.eye(2)).bfloat16()
        reader = Checkpoint(self.paths['base'])
        name = 'model.language_model.layers.0'
        key = name + '.proj.weight'
        block = dict(name=name, family='language', linear_keys=[key])
        row = dict(role=cf.GENERAL_ROLE, id='zero')
        cached = {'zero': dict(h=torch.zeros(1, 2, 2, dtype=torch.bfloat16), kw={})}
        stats, _ = engine.collect(model, block, cached, [row], reader, reader, 'calibflow')
        self.assertEqual(stats[key]['gram'].count_nonzero().item(), 0)
        with patch.object(adapter, 'replay', return_value={}), self.assertRaisesRegex(ValueError, 'activations'):
            engine.collect(model, block, cached, [row], reader, reader, 'calibflow')

    @requires_qwen
    def test_sample_source_and_general_quota(self):
        path = self.config(1., None)
        cfg = engine.read(path)
        sources = [*cfg['training_sources'].values(), cfg['settings']['cads_flow']['general_data']]
        for source in sources:
            Path(source).write_text(''.join(json.dumps({'question': str(i)}) + '\n' for i in range(5)))
        batch = dict(input_ids=torch.ones(1, 2, dtype=torch.long), attention_mask=torch.ones(1, 2))
        with patch('transformers.AutoProcessor.from_pretrained'), patch.object(engine, 'encode', return_value=batch):
            state = engine.prepare(path, 'calibflow', self.root / 'selection')
        info = state['data_sources'][cf.GENERAL_ROLE]
        self.assertEqual(info['sample_seed'], role_seed(42, cf.GENERAL_ROLE, 2))
        self.assertEqual(info['sampled'], 2)
        self.assertEqual(len(state['encoded']), 6)
        cfg['experts'][0]['role'] = cf.GENERAL_ROLE
        with self.assertRaisesRegex(ValueError, 'reserved'):
            engine.validate_config(cfg)


@requires_qwen
class TinyQwen(unittest.TestCase):
    def test_tables_and_mixed_attention_warm(self):
        with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()), \
             patch.object(sys.modules['transformers'], '__version__', '5.5.4'):
            root = Path(td).resolve()
            paths, rows, values = fixtures._fixture(root)
            path = fixtures._cfg(paths, 'calibflow', scope.preset('with-vision', 'calibflow'), root)
            cfg = engine.read(path)
            cfg['settings']['cads_flow'].update(gram_cache_dir=str(root / 'cache'))
            path.write_text(json.dumps(cfg))
            for label in ('cold', 'warm'):
                run = root / label
                engine.prepare(path, 'calibflow', run, fixture=(rows, values))
                with patch.object(adapter, 'capture', wraps=adapter.capture) as capture, \
                     patch.object(adapter, 'replay', wraps=adapter.replay) as replay:
                    engine.doctor(run, 'cpu')
                    engine.merge(run, 'cpu')
                    if label == 'warm':
                        self.assertEqual((capture.call_count, replay.call_count), (0, 0))
            a, b = (Checkpoint(engine.model_path(root / name)) for name in ('cold', 'warm'))
            for key in a.specs:
                self.assertTrue(torch.equal(a.get(key), b.get(key)), key)
