"""CLI/planner checks (stdlib-only) and mathematical contract tests for InvSpec."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'backends/smb') not in sys.path:
    sys.path.insert(0, str(ROOT / 'backends/smb'))

HAS_TORCH = importlib.util.find_spec('torch') is not None


class InvSpecCLI(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.data = self.root / 'sample.jsonl'
        self.data.write_text(''.join(json.dumps({'question': str(i)}) + '\n' for i in range(256)))
        self.common = [
            '--base', '/models/base', '--expert', 'a=/models/a', '--expert', 'b=/models/b',
            '--data', f'a={self.data}', '--data', f'b={self.data}', '--gpus', '0',
            '--output', str(self.root / 'run/model'),
        ]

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
        for alias in ('invspec', 'inv-spec', 'calibflow-v2', 'calibflow-inv'):
            plan = self.invoke(alias)
            opts = plan['settings']['invspec']
            self.assertEqual(plan['backend'], 'smb')
            self.assertEqual(plan['request']['method'], 'invspec')
            self.assertEqual(plan['request']['samples_per_expert'], 256)
            self.assertEqual((opts['anchor_mode'], opts['anchor_model']), ('anchor', '/models/base'))
            self.assertEqual(opts['solver'], 'rdr8_f64')
            self.assertEqual((opts['tikhonov_tau'], opts['tikhonov_mode'], opts['tikhonov_mix']), (8.0, 'quad_f64', 0.5))
            self.assertTrue(opts['project_proxy'])
            self.assertTrue(opts['conorm'])
            dry = self.invoke(
                alias, '--parameter-scope', 'gemma4', '--lambda-gen', '1',
                '--general-data', str(self.data), '--invspec-conorm', '0',
                '--invspec-solver', 'rdr8_f32', launcher=True,
            )
            self.assertEqual(dry['baseline'], 'invspec')
            self.assertEqual(dry['lambda_gen'], 1.0)
            self.assertEqual(dry['invspec_conorm'], False)
            self.assertEqual(dry['invspec_solver'], 'rdr8_f32')

    def test_guards_and_option_isolation(self):
        cache = str(self.root / 'cache')
        opts = self.invoke(
            'invspec', '--lambda-gen', '1.0', '--general-data', str(self.data),
            '--general-samples', '128', '--invspec-inv-energy-min', '0.0001',
            '--invspec-alpha-override', '1.0', '--cads-gram-cache', cache,
        )['settings']['invspec']
        self.assertEqual((opts['lambda_gen'], opts['general_samples'], opts['gram_cache_dir']), (1.0, 128, cache))
        self.assertAlmostEqual(opts['inv_energy_min'], 1e-4)
        self.assertAlmostEqual(opts['alpha_override'], 1.0)
        for bad in (
            ['--lambda-gen', '1'],
            ['--invspec-tikhonov-mix', '1.5'],
            ['--invspec-energy-deadzone', '0.5'],
            ['--invspec-alpha-override', '1.2'],
            ['--calibflow-trust-cap', '0.2'],
        ):
            self.invoke('invspec', *bad, bad=True)
        for flag, val in (('--invspec-solver', 'rdr8_f64'), ('--invspec-conorm', '1')):
            self.invoke('calibflow', flag, val, bad=True)


@unittest.skipUnless(HAS_TORCH, 'requires torch')
class InvSpecMathContracts(unittest.TestCase):
    def test_rdr8_matches_cram3(self):
        import torch
        from smb.invspec import apply_phi1_cram3_torch, apply_phi1_rdr8_torch

        torch.manual_seed(0)
        d_out, d_in = 48, 64
        a = torch.randn(d_in, d_in)
        h = a.T @ a / d_in + 0.05 * torch.eye(d_in)
        y = torch.randn(d_out, d_in)
        out_rdr = apply_phi1_rdr8_torch(h, y, 2.5, work_dtype=torch.float64)
        out_cram = apply_phi1_cram3_torch(h, y, 2.5, work_dtype=torch.float64)
        rel = float((out_rdr - out_cram).norm() / out_cram.norm())
        self.assertLess(rel, 5e-4)

    def test_clone_and_isotropic_noise_invariance(self):
        import torch
        from smb.invspec import solve_invspec_layer

        torch.manual_seed(7)
        d_out, d_in = 96, 128
        base = torch.randn(d_out, d_in) * 0.1
        # Structured low-rank expert deltas (rank 4)
        d1 = torch.randn(d_out, 4) @ torch.randn(4, d_in) * 0.05
        d2 = torch.randn(d_out, 4) @ torch.randn(4, d_in) * 0.04
        g1 = torch.randn(32, d_in); g1 = g1.T @ g1 / 32.0
        g2 = torch.randn(32, d_in); g2 = g2.T @ g2 / 32.0
        gg = torch.randn(32, d_in); gg = gg.T @ gg / 32.0

        cfg = {'lambda_gen': 1.0, 'general_data': '/tmp/dummy.jsonl', 'rho_gen': 0.35, 'tikhonov_tau': 8.0}
        clean_w, clean_info = solve_invspec_layer(base, [base + d1, base + d2], [g1, g2], cfg, general_gram=gg)

        # Inject 2 exact clones of expert 1 + 2 equal-norm isotropic Gaussian noise checkpoints
        n1 = torch.randn(d_out, d_in)
        n1 = n1 * (d1.norm() / n1.norm())
        n2 = torch.randn(d_out, d_in)
        n2 = n2 * (d2.norm() / n2.norm())
        gn1 = torch.randn(32, d_in); gn1 = gn1.T @ gn1 / 32.0
        gn2 = torch.randn(32, d_in); gn2 = gn2.T @ gn2 / 32.0
        poll_w, poll_info = solve_invspec_layer(
            base,
            [base + d1, base + d2, base + d1.clone(), base + d1.clone(), base + n1, base + n2],
            [g1, g2, g1.clone(), g1.clone(), gn1, gn2],
            cfg,
            general_gram=gg,
        )
        # Isotropic noise experts receive exact zero gate and zero weight
        self.assertEqual(poll_info['q_gate'][4], 0.0)
        self.assertEqual(poll_info['q_gate'][5], 0.0)
        self.assertEqual(poll_info['weights'][4], 0.0)
        self.assertEqual(poll_info['weights'][5], 0.0)
        # Exact clone + noise invariance of merged weight delta
        rel_diff = float((poll_w.float() - clean_w.float()).norm() / (clean_w.float() - base).norm().clamp_min(1e-8))
        self.assertLess(rel_diff, 1e-3)

    def test_3d_moe_batched_parity_and_unrouted_fallback(self):
        import torch
        from smb.invspec import solve_invspec_layer, solve_invspec_layer_3d

        torch.manual_seed(11)
        e_num, d_out, d_in = 4, 64, 64
        base = torch.randn(e_num, d_out, d_in) * 0.1
        e1 = base.clone()
        e2 = base.clone()
        # Slice 0 & 1 active on both; slice 2 untouched; slice 3 active with missing Gram (unrouted)
        for s in (0, 1, 3):
            e1[s] += torch.randn(d_out, 4) @ torch.randn(4, d_in) * 0.05
            e2[s] += torch.randn(d_out, 4) @ torch.randn(4, d_in) * 0.04
        g1 = [torch.randn(24, d_in).T @ torch.randn(24, d_in) for _ in range(e_num)]
        g1 = [g.T @ g / 24.0 for g in g1]
        g2 = [g.T @ g / 24.0 for g in [torch.randn(24, d_in) for _ in range(e_num)]]
        g1[3] = None
        g2[3] = None
        gg = [g.T @ g / 24.0 for g in [torch.randn(24, d_in) for _ in range(e_num)]]

        cfg = {'lambda_gen': 1.0, 'general_data': '/tmp/dummy.jsonl', 'rho_gen': 0.35, 'tikhonov_tau': 8.0}
        out_3d, diag_3d = solve_invspec_layer_3d(base, [e1, e2], [g1, g2], cfg, general_grams_per_slice=gg)
        self.assertEqual(diag_3d['slices_modified'], 3)
        self.assertEqual(diag_3d['slices_zero_delta'], 1)
        self.assertTrue(torch.equal(out_3d[2], base[2].to(torch.bfloat16)))
        # Exact parity with 2D solver on routed slice 0
        out_2d_0, _ = solve_invspec_layer(base[0], [e1[0], e2[0]], [g1[0], g2[0]], cfg, general_gram=gg[0])
        rel0 = float((out_3d[0].float() - out_2d_0.float()).norm() / out_2d_0.float().norm().clamp_min(1e-8))
        self.assertLess(rel0, 2e-3)
        self.assertTrue(bool(torch.isfinite(out_3d).all()))

    def test_conorm_1d_anchored_formula(self):
        import torch
        from smb.invspec import conorm_1d_value

        class _MockReader:
            is_virtual_delta = False
            def __init__(self, t): self.specs = {'n.weight': {'shape': list(t.shape)}}; self._t = t
            def get(self, k): return self._t

        b = torch.ones(16)
        r0 = _MockReader(b)
        r1 = _MockReader(b + 0.4)
        r2 = _MockReader(b + 0.8)
        out = conorm_1d_value('n.weight', [r0, r1, r2], [1.0, 3.0], lambda_gen=1.0, rho_gen=0.5, scale_anchor_mode='proportional')
        # w_sum=4.0, eff_lam = 1.0 * 0.5 * 4.0 = 2.0 => d* = (1*0.4 + 3*0.8)/(4 + 2) = 2.8/6 = 0.4667
        expected = (b + 2.8 / 6.0).to(torch.bfloat16)
        self.assertTrue(torch.allclose(out.float(), expected.float(), atol=1e-2))

    def test_norm_guard_opposing_and_many_clones_invariance(self):
        import torch
        from smb.invspec import solve_invspec_layer

        torch.manual_seed(0)
        d_out, d_in = 96, 128
        base = torch.randn(d_out, d_in) * 0.1
        d1 = torch.randn(d_out, 4) @ torch.randn(4, d_in) * 0.05
        g1 = torch.randn(48, d_in); g1 = g1.T @ g1 / 48.0
        g2 = torch.randn(48, d_in); g2 = g2.T @ g2 / 48.0
        # Opposing updates cancel vector mean ||d.mean(0)|| but remain bounded in spectral norm
        w_opp, info_opp = solve_invspec_layer(base, [base + d1, base - 0.99 * d1], [g1, g2])
        self.assertTrue(bool(torch.isfinite(w_opp).all()))
        self.assertLess(info_opp['dstar_vs_mean'], 12.0)

        # Adding 50 exact clones of a tiny expert must preserve exact clone invariance without tripping the guard
        d_small = torch.randn(d_out, 4) @ torch.randn(4, d_in) * 0.0005
        w_ref, _ = solve_invspec_layer(base, [base + d1, base + d_small], [g1, g2])
        w_clones, _ = solve_invspec_layer(base, [base + d1] + [base + d_small] * 50, [g1] + [g2] * 50)
        rel = float((w_clones.float() - w_ref.float()).norm() / (w_ref.float() - base).norm().clamp_min(1e-8))
        self.assertLess(rel, 1e-3)

    def test_2d_3d_parity_on_mixed_routed_unrouted_grams(self):
        import torch
        from smb.invspec import solve_invspec_layer, solve_invspec_layer_3d

        torch.manual_seed(11)
        d_out, d_in = 96, 128
        base = torch.randn(d_out, d_in) * 0.1
        d1 = torch.randn(d_out, 4) @ torch.randn(4, d_in) * 0.05
        d2 = torch.randn(d_out, 4) @ torch.randn(4, d_in) * 0.04
        g1 = torch.randn(48, d_in); g1 = g1.T @ g1 / 48.0
        for project_proxy in (False, True):
            cfg = {'project_proxy': project_proxy, 'tikhonov_tau': 8.0}
            w2d, info2d = solve_invspec_layer(base, [base + d1, base + d2], [g1, None], cfg)
            w3d, _ = solve_invspec_layer_3d(
                base.unsqueeze(0), [(base + d1).unsqueeze(0), (base + d2).unsqueeze(0)], [[g1], [None]], cfg
            )
            self.assertAlmostEqual(info2d['alphas'][0], 0.42, places=3)
            self.assertEqual(info2d['alphas'][1], 0.0)
            rel = float((w2d.float() - w3d[0].float()).norm() / (w3d[0].float() - base).norm().clamp_min(1e-8))
            self.assertLess(rel, 2e-3)


if __name__ == '__main__':
    unittest.main()
