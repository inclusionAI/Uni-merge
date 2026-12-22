"""The CalibFlow launcher and planner must work without importing torch."""
from __future__ import annotations

import json
import hashlib
import io
import random
from contextlib import redirect_stdout
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backends/smb'))


class Planner(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.data = self.root / 'sample.jsonl'
        self.data.write_text(''.join(json.dumps({'question': str(i)}) + '\n' for i in range(256)))
        self.common = ['--base', '/models/base', '--expert', 'a=/models/a', '--expert', 'b=/models/b',
                       '--data', f'a={self.data}', '--data', f'b={self.data}', '--gpus', '0',
                       '--output', str(self.root / 'run/model')]

    def invoke(self, method, *flags, launcher=False, bad=False):
        cmd = ['scripts/merge.py', '--dry-run', '--baseline'] if launcher else ['core/baseline.py', 'plan', '--method']
        proc = subprocess.run([sys.executable, '-B', *cmd, method, *self.common, *flags],
                              cwd=ROOT, capture_output=True, text=True)
        if bad:
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn('ValueError', proc.stderr)
            return
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout if launcher else proc.stdout.splitlines()[-1])

    def test_defaults_and_aliases(self):
        for method in ('calibflow', 'cads-flow-v2'):
            plan = self.invoke(method)
            opts = plan['settings']['cads_flow']
            self.assertEqual(plan['backend'], 'smb')
            self.assertEqual(plan['request']['samples_per_expert'], 256)
            self.assertEqual((opts['anchor_mode'], opts['anchor_model']), ('anchor', '/models/base'))
            self.assertEqual((opts['mode'], opts['reweight_mode']), ('calibflow', 'smooth_tanh'))
            self.assertEqual((opts['lambda_gen'], opts['general_samples'], opts['time_horizon']), (0., 256, 2.5))
            dry = self.invoke(method, '--parameter-scope', 'without-vision', '--lambda-gen', '1',
                              '--general-data', str(self.data), launcher=True)
            self.assertEqual(dry['baseline'], 'calibflow')
            self.assertEqual(dry['lambda_gen'], 1.)
            self.assertEqual(dry['calibration'][0]['samples'], 256)
        self.assertFalse((self.root / 'run').exists())

    def test_budget_and_reweight_parameters(self):
        dry = self.invoke('calibflow', '--samples-per-expert', '16',
                          '--general-data', str(self.data), '--general-samples', '12',
                          '--lambda-gen', '0.5', '--calibflow-gamma-max', '0.3',
                          '--calibflow-tau', '4', '--calibflow-min-scale', '0.1',
                          '--sample-seed-mode', 'legacy', launcher=True)
        self.assertEqual([s['samples'] for s in dry['calibration']], [16, 16])
        self.assertEqual(dry['general_samples'], 12)
        self.assertEqual(dry['calibflow_gamma_max'], 0.3)
        self.assertEqual(dry['calibflow_tau'], 4.)
        self.assertEqual(dry['calibflow_min_scale'], 0.1)
        self.assertEqual(dry['sample_seed_mode'], 'legacy')

    def test_options_and_guards(self):
        cache = str(self.root / 'cache')
        opts = self.invoke('calibflow', '--lambda-gen', '2', '--general-data', str(self.data),
                           '--general-samples', '128', '--calibflow-reweight-mode', 'none',
                           '--calibflow-time-horizon', '3', '--cads-gram-cache', cache)['settings']['cads_flow']
        self.assertEqual((opts['lambda_gen'], opts['general_samples'], opts['gram_cache_dir']), (2, 128, cache))
        self.assertEqual((opts['reweight_mode'], opts['time_horizon']), ('none', 3.))
        self.assertEqual(self.invoke('calibflow', '--cads-anchor-mode', 'expert_native')['settings']
                         ['cads_flow']['anchor_mode'], 'expert_native')
        for bad in (['--lambda-gen', '1'], ['--lambda-gen', 'nan'], ['--general-samples', '0'],
                    ['--cads-gram-cache', str(self.root / 'run/cache')],
                    ['--cads-gram-cache', cache, '--cads-anchor-mode', 'expert_native']):
            self.invoke('calibflow', *bad, bad=True)
        for flag, value in (('--general-data', str(self.data)), ('--lambda-gen', '0'), ('--general-samples', '1'),
                            ('--calibflow-time-horizon', '1'), ('--calibflow-reweight-mode', 'none'),
                            ('--cads-gram-cache', cache)):
            self.invoke('cads-flow', flag, value, bad=True)
        for method in ('cads-flow', 'cads-flow-irls'):
            opts = self.invoke(method, '--cads-gram-cache', cache, '--cads-anchor-model', '/models/base')
            self.assertEqual(opts['settings']['cads_flow']['gram_cache_dir'], cache)


class Sampling(unittest.TestCase):
    def test_role_stable_nested_selection(self):
        from smb.data import role_seed, sample_source
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            source = Path(tmp) / 'data.jsonl'
            source.write_text('bad record\n' + ''.join(json.dumps({'question': str(i % 600)}) + '\n'
                                                       for i in range(11000)))
            def draw(n, pos):
                seed = role_seed(42, 'med', pos)
                self.assertEqual(seed, int.from_bytes(hashlib.sha256(b'42:med').digest()[:4], 'big'))
                rows, _ = sample_source(source, 'med', n, seed)
                return [row['id'] for row in rows]
            reference = draw(384, 0)
            for n in (4, 8, 16, 256, 384):
                self.assertEqual(draw(n, 3), reference[:n])
            self.assertEqual(role_seed(42, 'med', 3, 'position'), 45)
            self.assertEqual(role_seed(42, 'med', 3, 'legacy'), 45)
            self.assertNotEqual(role_seed(42, 'med', 0), role_seed(42, 'other', 0))


    def test_legacy_reservoir_reproduces_upstream_selection(self):
        from smb.data import role_seed, sample_source
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            source = Path(tmp) / 'data.jsonl'
            source.write_text(''.join(json.dumps({'question': str(i)}) + '\n' for i in range(500)))
            quota = 12
            seed = role_seed(42, 'med', 2, 'legacy')
            rng = random.Random(seed)
            capacity = max(4 * quota, 40)
            reservoir = list(range(1, capacity + 1))
            for line in range(capacity + 1, 501):
                chosen = rng.randrange(line)
                if chosen < capacity:
                    reservoir[chosen] = line
            rng.shuffle(reservoir)
            rows, info = sample_source(source, 'med', quota, seed, legacy=True)
            self.assertEqual([row['source_line'] for row in rows], reservoir[:quota])
            self.assertEqual(info['schema_eligible'], 500)
