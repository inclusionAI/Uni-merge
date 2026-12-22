import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import torch
from safetensors.torch import load_file, save_file
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from core import parameter_scope as scope


class SharedScope(unittest.TestCase):
    def setUp(self):
        self.old = scope.os.environ.get('MERGE_PARAMETER_SCOPE_JSON')

    def tearDown(self):
        if self.old is None:
            scope.os.environ.pop('MERGE_PARAMETER_SCOPE_JSON', None)
        else:
            scope.os.environ['MERGE_PARAMETER_SCOPE_JSON'] = self.old

    def test_with_vision_default_and_custom_exclusion(self):
        specs = {k: {'dtype': 'BF16', 'shape': shape} for k, shape in [
            ('model.visual.pos_embed.weight', [4, 2]),
            ('model.visual.blocks.0.attn.qkv.weight', [2, 2]),
            ('model.language_model.layers.0.mlp.weight', [2, 2]),
            ('model.foo', [2, 2, 2]),
            ('model.norm.weight', [2]),
            ('model.language_model.embed_tokens.weight', [3, 2]),
            ('lm_head.weight', [3, 2]),
            ('mtp.fc.weight', [2, 2]),
        ]}
        scope.activate(scope.preset('with-vision', 'regmean'))
        m = scope.manifest(specs)
        self.assertEqual(len(m['solver_names']), 4)
        self.assertEqual(m['expert_mean_names'], ['model.language_model.embed_tokens.weight'])
        self.assertIn('lm_head.weight', m['solver_names'])
        self.assertNotIn('mtp.fc.weight', m['solver_names'])

        p = dict(scope.preset('with-vision', 'mean'), exclude_regex=['.*visual.*', '.*embed_tokens.*', '.*lm_head.*', '.*norm.*'])
        scope.activate(p)
        self.assertEqual(scope.manifest(specs)['solver_names'], ['model.language_model.layers.0.mlp.weight'])
        for backend in ['pmb', 'smb']:
            sys.path.insert(0, str(ROOT / f'backends/{backend}'))
            path = ROOT / f'backends/{backend}/{backend}/common.py'
            sp = importlib.util.spec_from_file_location(backend + '_scope_common', path)
            mod = importlib.util.module_from_spec(sp)
            sp.loader.exec_module(mod)
            for k, v in specs.items():
                self.assertEqual(mod.selected(k, v), scope.selected(k, v))

    def test_regmean_assembly_with_per_baseline_scope(self):
        sys.path.insert(0, str(ROOT / 'backends/smb/regmean'))
        import runner
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = root / 'base'
            experts = [root / 'a', root / 'b']
            work = root / 'work'
            (work / 'merged').mkdir(parents=True)
            values = {
                'model.linear.weight': torch.eye(2).bfloat16(),
                'model.language_model.embed_tokens.weight': torch.ones(4, 2).bfloat16(),
                'model.other': torch.ones(2, 2, 2).bfloat16(),
                'mtp.fc.weight': torch.ones(2, 2),
            }
            for i, p in enumerate([base] + experts):
                p.mkdir()
                save_file({k: v + i for k, v in values.items()}, str(p / 'model.safetensors'))
                (p / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {k: 'model.safetensors' for k in values}}))
                (p / 'config.json').write_text('{}')
            scope.activate(scope.preset('with-vision', 'regmean'))
            names, _ = runner.partitions(base)
            self.assertEqual(names, ['model.linear.weight'])
            solved = torch.full((2, 2), 7, dtype=torch.bfloat16)
            torch.save(solved, work / 'merged' / runner.filename(names[0]))
            runner.assemble({'base': str(base), 'experts': list(map(str, experts)), 'work': str(work), 'output': str(root / 'out')}, names)
            result = load_file(str(next((root / 'out').glob('*.safetensors'))))
            torch.testing.assert_close(result['model.linear.weight'], solved, rtol=0, atol=0)
            # embed_tokens uses equal_embedding_mean of experts (+1 and +2 -> +1.5)
            expected_emb = ((values['model.language_model.embed_tokens.weight'] + 1).float() + (values['model.language_model.embed_tokens.weight'] + 2).float()) / 2
            torch.testing.assert_close(result['model.language_model.embed_tokens.weight'], expected_emb.bfloat16(), rtol=0, atol=0)
            torch.testing.assert_close(result['mtp.fc.weight'], values['mtp.fc.weight'], rtol=0, atol=0)

    def test_mean_delta_historical_bf16_order(self):
        torch.manual_seed(17)
        b = torch.randn(7, 5).bfloat16()
        es = [torch.randn(7, 5).bfloat16() for _ in range(4)]
        ds = [e - b for e in es]
        avg = ds[0].clone()
        for i, d in enumerate(ds[1:], 1):
            avg += (d - avg) / (i + 1)
        torch.testing.assert_close(scope.mean_delta(b, iter(es)), b + avg, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
