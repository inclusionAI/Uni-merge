"""Per-baseline configs/{with-vision,without-vision}/<baseline>.json and custom scope checks."""
import ast, json, os, subprocess, sys, tempfile, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import baseline
from core import parameter_scope as scope


class ScopeTests(unittest.TestCase):
    def setUp(self):
        self.old = os.environ.get('MERGE_PARAMETER_SCOPE_JSON')

    def tearDown(self):
        if self.old is None:
            os.environ.pop('MERGE_PARAMETER_SCOPE_JSON', None)
        else:
            os.environ['MERGE_PARAMETER_SCOPE_JSON'] = self.old

    def test_both_builtin_scope_folders_have_all_eighteen_files_and_no_test_profile(self):
        for folder in ('with-vision', 'without-vision'):
            d = ROOT / 'configs' / folder
            self.assertTrue(d.is_dir(), folder)
            files = sorted(p.stem for p in d.glob('*.json'))
            self.assertEqual(len(files), 18)
            self.assertEqual(files, sorted(baseline.METHODS))
            for method in baseline.METHODS:
                pol = scope.preset(folder, method)
                self.assertEqual(pol['baseline'], method)
                self.assertNotIn('profile', pol)

    def test_with_vision_vs_without_vision_manifest_selection(self):
        visual = [
            'visual.blocks.0.attn.qkv.weight',
            'model.visual.blocks.0.attn.qkv.weight',
            'model.visual.merger.linear_fc1.weight',
            'model.visual.pos_embed.weight',
        ]
        specs = {
            **{k: {'dtype': 'BF16', 'shape': [4, 4]} for k in visual},
            'model.language_model.layers.0.self_attn.q_proj.weight': {'dtype': 'BF16', 'shape': [4, 4]},
            'model.language_model.embed_tokens.weight': {'dtype': 'BF16', 'shape': [10, 4]},
            'lm_head.weight': {'dtype': 'BF16', 'shape': [10, 4]},
            'model.language_model.layers.0.linear_attn.A_log': {'dtype': 'BF16', 'shape': [4]},
            'mtp.fc.weight': {'dtype': 'BF16', 'shape': [4, 4]},
            'counter': {'dtype': 'I64', 'shape': [1]},
        }
        # with-vision: visual matrices in solver_names
        scope.activate(scope.preset('with-vision', 'optmerge'))
        m_wv = scope.manifest(specs)
        for k in visual:
            self.assertIn(k, m_wv['solver_names'])
        self.assertEqual(m_wv['expert_mean_names'], ['model.language_model.embed_tokens.weight'])
        self.assertIn('lm_head.weight', m_wv['solver_names'])

        # without-vision: all visual tensors moved to base_names (copy_base), language rules preserved
        scope.activate(scope.preset('without-vision', 'optmerge'))
        m_wov = scope.manifest(specs)
        for k in visual:
            self.assertIn(k, m_wov['base_names'])
            self.assertNotIn(k, m_wov['solver_names'])
        self.assertEqual(m_wov['expert_mean_names'], ['model.language_model.embed_tokens.weight'])
        self.assertIn('lm_head.weight', m_wov['solver_names'])
        self.assertIn('model.language_model.layers.0.self_attn.q_proj.weight', m_wov['solver_names'])

        # ProDistill without-vision optimizes only language blocks and excludes visual weights
        pol_pd = scope.preset('without-vision', 'prodistill')
        self.assertEqual(pol_pd['optimized_blocks'], ['model.language_model.layers.*'])
        scope.activate(pol_pd)
        for k in visual:
            self.assertFalse(scope.selected(k, {'dtype': 'BF16'}))
        self.assertTrue(scope.selected('model.language_model.embed_tokens.weight', {'dtype': 'BF16'}))

    def test_launcher_with_both_builtin_presets_and_custom_paths(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            custom_dir = td_path / 'custom-scopes'
            custom_dir.mkdir()
            ta_policy = scope.preset('without-vision', 'ta')
            (custom_dir / 'ta.json').write_text(json.dumps(ta_policy), encoding='utf-8')
            single_json = td_path / 'single.json'
            single_json.write_text(json.dumps(ta_policy), encoding='utf-8')

            for arg in ('with-vision', 'without-vision', str(custom_dir), str(single_json)):
                expected = scope.preset(arg, 'ta')
                cmd = [sys.executable, '-B', str(ROOT / 'scripts/merge.py'), '--baseline', 'ta',
                       '--base', '/models/base', '--expert', 'a=/models/a', '--expert', 'b=/models/b',
                       '--gpus', '0', '--output', '/plans/scope-check/model', '--parameter-scope', arg, '--dry-run']
                out = json.loads(subprocess.check_output(cmd, cwd=ROOT, text=True))
                self.assertEqual(out['parameter_scope'], expected)

        # Verify EMPP switches req['scope'] between e0_full_vlm_matched and language_only
        with tempfile.TemporaryDirectory() as td:
            da = Path(td) / 'a.jsonl'; db = Path(td) / 'b.jsonl'
            da.write_text('{}\n'); db.write_text('{}\n')
            for mode, want_scope in (('with-vision', 'e0_full_vlm_matched'), ('without-vision', 'language_only')):
                cmd = [sys.executable, '-B', str(ROOT / 'core/baseline.py'), 'plan', '--method', 'expert-merging-plus',
                       '--parameter-scope', mode, '--base', '/models/base', '--expert', 'a=/models/a', '--expert', 'b=/models/b',
                       '--data', f'a={da}', '--data', f'b={db}', '--output', '/plans/empp-plan/model']
                out = [json.loads(x) for x in subprocess.check_output(cmd, cwd=ROOT, text=True).splitlines()][-1]
                self.assertEqual(out['request']['scope'], want_scope)

    def test_backend_selectors(self):
        for mode, want_vis in (('with-vision', True), ('without-vision', False)):
            scope.activate(scope.preset(mode, 'mean'))
            for rel in ('backends/pmb/pmb/common.py', 'backends/smb/smb/common.py', 'backends/empp/empp/prepare.py'):
                path = ROOT / rel
                tree = ast.parse(path.read_text())
                fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'selected')
                env = {'__file__': str(path), 'Path': Path, 're': __import__('re')}
                exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), 'exec'), env)
                args = ('e0_full_vlm_matched' if want_vis else 'language_only',) if 'empp' in rel else ()
                self.assertEqual(env['selected']('model.visual.blocks.0.attn.qkv.weight', {'dtype': 'BF16'}, *args), want_vis)
                self.assertTrue(env['selected']('model.language_model.layers.0.self_attn.q_proj.weight', {'dtype': 'BF16'}, *args))

    def test_removed_names(self):
        for name in ('old', 'test', 'no-vision'):
            with self.assertRaises(ValueError):
                scope.preset(name, 'ta')


if __name__ == '__main__':
    unittest.main()
