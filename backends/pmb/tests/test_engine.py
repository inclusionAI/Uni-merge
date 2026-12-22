import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from safetensors.torch import save_file, load_file
from pmb.common import ROOT, read, sha, write
from pmb.engine import prepare, doctor, merge, load_run, verify, validate_config


def fixture(root):
    cfg = read(ROOT/'configs/online_pair.json'); cfg['compatibility']=None
    cfg['settings']['poe'] |= {'block_rows':3, 'steps':3, 'jitter':.1, 'tol':.1}
    keys = {
        'model.language_model.layers.0.mlp.down_proj.weight':(4,7),
        'model.language_model.layers.0.linear_attn.A_log':(4,),
        'model.language_model.layers.0.input_layernorm.weight':(4,),
        'model.language_model.embed_tokens.weight':(12,4),
        'lm_head.weight':(12,4),
        'model.visual.blocks.0.attn.qkv.weight':(6,4),
        'model.visual.merger.linear_fc1.weight':(4,6),
        'model.visual.patch_embed.proj.weight':(4,3,2,2),
        'mtp.fc.weight':(4,8)}
    torch.manual_seed(1)
    base = {k:torch.randn(shape) for k,shape in keys.items()}
    for index,name in enumerate(('base','perception','ocr')):
        path=root/name; path.mkdir()
        write(path/'config.json', {'model_type':'fixture', 'architectures':['Fixture']})
        write(path/'generation_config.json', {'bos_token_id':1,'eos_token_id':2,'pad_token_id':0})
        state = {k:v.clone() if index==0 else v+torch.randn_like(v)*.1*index for k,v in base.items()}
        save_file(state, str(path/'model.safetensors'))
        if index==0: cfg['base_path']=str(path)
        else: cfg['experts'][index-1]['path']=str(path)
    write(root/'config.json',cfg)
    return cfg


class Engine(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='pmb-fixture-'); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name).resolve(); self.cfg=fixture(self.root)
        self.disk=patch('pmb.engine.shutil.disk_usage',return_value=SimpleNamespace(free=1024**4))
        self.disk.start(); self.addCleanup(self.disk.stop)

    def prepared(self,method='svc'):
        root=self.root/('run-'+method)
        prepare(self.root/'config.json',method,root); return root

    def test_all_methods_roundtrip_and_source_integrity(self):
        sources=[sha(self.root/name/'model.safetensors') for name in ('base','perception','ocr')]
        for method in ('ta','svc','csp','poe-ebm','mean'):
            with self.subTest(method=method):
                root=self.prepared(method); doctor(root,'cpu'); merge(root,['cpu'],subprocesses=False)
                report=verify(root); self.assertEqual(report['tensors'],9)
                state=load_run(root)
                mtp=next(r for r in state['scope'] if r['key']=='mtp.fc.weight')
                value=load_file(root/'merged-model'/('tensor-'+mtp['id']+'.safetensors'))[mtp['key']]
                self.assertEqual(value.dtype,torch.float32)
                torch.testing.assert_close(value,load_file(self.root/'base/model.safetensors')[mtp['key']],rtol=0,atol=0)
                self.assertEqual(read(root/'summary.json')['physical_full_model_copies'],1)
        self.assertEqual(sources,[sha(self.root/name/'model.safetensors') for name in ('base','perception','ocr')])

    def test_vocab_scope_svc_csp_poe(self):
        from core.parameter_scope import preset
        vocab = ('model.language_model.embed_tokens.weight', 'lm_head.weight')
        for method in ('svc', 'csp', 'poe-ebm'):
            custom_no_vocab = dict(preset('with-vision', method), exclude_regex=['.*embed_tokens.*', '.*lm_head.*'], expert_mean_keys=[])
            for mode, pol in (('with-vision', preset('with-vision', method)), ('no-vocab', custom_no_vocab)):
                with self.subTest(method=method, mode=mode), patch.dict('os.environ'):
                    cfg = dict(self.cfg, parameter_scope_policy=pol)
                    config = self.root/f'{method}-{mode}.json'
                    write(config, cfg)
                    root = self.root/f'run-{method}-{mode}'
                    prepare(config, method, root)
                    doctor(root, 'cpu')
                    merge(root, ['cpu'], subprocesses=False)
                    rows = {r['key']:r for r in load_run(root)['scope']}
                    self.assertEqual(rows['model.visual.blocks.0.attn.qkv.weight']['action'], 'matrix')
                    for key in vocab:
                        row = rows[key]
                        self.assertEqual(row['action'], 'expert_mean' if mode == 'with-vision' else 'copy_base')
                        weights = [load_file(self.root/n/'model.safetensors')[key] for n in ('perception','ocr')]
                        expected = torch.stack(weights).mean(0) if mode == 'with-vision' else load_file(self.root/'base/model.safetensors')[key]
                        actual = load_file(root/'merged-model'/('tensor-'+row['id']+'.safetensors'))[key]
                        torch.testing.assert_close(actual, expected.bfloat16(), rtol=0, atol=0)

    def test_partial_resume_preserves_completed_shards(self):
        root=self.prepared(); doctor(root,'cpu')
        merge(root,['cpu'],limit=2,subprocesses=False)
        files=list((root/'merged-model').glob('*.safetensors'))
        self.assertEqual(len(files),2)
        mtimes={p.name:p.stat().st_mtime_ns for p in files}
        self.assertFalse((root/'merged-model/_SUCCESS.json').exists())
        merge(root,['cpu'],subprocesses=False)
        self.assertEqual(mtimes,{p.name:p.stat().st_mtime_ns for p in files})
        verify(root)

    def test_cpu_subprocess_export(self):
        root=self.prepared('ta'); doctor(root,'cpu'); merge(root,['cpu'])
        verify(root)

    def test_tampered_partial_shard_rejected(self):
        root=self.prepared(); doctor(root,'cpu'); merge(root,['cpu'],limit=1,subprocesses=False)
        next((root/'merged-model').glob('*.safetensors')).write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError,'receipt mismatch'):
            merge(root,['cpu'],subprocesses=False)

    def test_missing_doctor_rejected(self):
        with self.assertRaises(FileNotFoundError): merge(self.prepared(),['cpu'],subprocesses=False)

    def test_changed_run_config_rejected(self):
        root=self.prepared(); data=read(root/'run.json'); data['config']['settings']['final_scale']=.1
        (root/'run.json').write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,'hash mismatch'): load_run(root)

    def test_source_edit_rejected(self):
        root=self.prepared(); (self.root/'ocr/config.json').write_text('{}')
        with self.assertRaises(ValueError): load_run(root)

    def test_output_source_overlap_rejected(self):
        with self.assertRaises(ValueError): prepare(self.root/'config.json','svc',self.root/'base/out')

    def test_existing_output_not_overwritten(self):
        root=self.prepared()
        with self.assertRaises(FileExistsError): prepare(self.root/'config.json','svc',root)

    def test_symlink_run_rejected(self):
        target=self.root/'alias'; target.symlink_to(self.root/'missing')
        with self.assertRaises(ValueError): prepare(self.root/'config.json','svc',target)

    def test_unknown_knob_rejected(self):
        self.cfg['settings']['misspelled_scale']=1
        with self.assertRaises(ValueError): validate_config(self.cfg)

    def test_unknown_schema_rejected(self):
        self.cfg['schema_version']=2
        with self.assertRaisesRegex(ValueError,'schema_version'): validate_config(self.cfg)

    def test_config_used_tamper_rejected(self):
        root=self.prepared(); (root/'config.used.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'config.used.json'): load_run(root)

    def test_success_written_after_receipts(self):
        root=self.prepared('ta'); doctor(root,'cpu')
        def checked_write(path,value):
            if str(path).endswith('merged-model/_SUCCESS.json'):
                self.assertTrue((root/'verify.json').is_file())
                self.assertTrue((root/'summary.json').is_file())
            return write(path,value)
        with patch('pmb.engine.write',side_effect=checked_write):
            merge(root,['cpu'],subprocesses=False)

    def test_shape_mismatch_rejected(self):
        data=load_file(self.root/'ocr/model.safetensors'); data['lm_head.weight']=torch.ones(2,2)
        save_file(data,str(self.root/'ocr/model.safetensors'))
        with self.assertRaises(ValueError): self.prepared()

    def test_extra_output_shard_rejected(self):
        root=self.prepared('ta'); doctor(root,'cpu'); merge(root,['cpu'],subprocesses=False)
        save_file({'bad':torch.ones(1)},str(root/'merged-model/unexpected.safetensors'))
        with self.assertRaisesRegex(ValueError,'extra/missing'): verify(root)

    def test_output_sidecar_tamper_rejected(self):
        root=self.prepared('ta'); doctor(root,'cpu'); merge(root,['cpu'],subprocesses=False)
        (root/'merged-model/generation_config.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'checksum mismatch'): verify(root)

    def test_missing_success_rejected(self):
        root=self.prepared('ta'); doctor(root,'cpu'); merge(root,['cpu'],subprocesses=False)
        (root/'merged-model/_SUCCESS.json').unlink()
        with self.assertRaises(FileNotFoundError): verify(root)

    def test_untracked_sidecar_rejected(self):
        root=self.prepared('ta'); doctor(root,'cpu'); merge(root,['cpu'],subprocesses=False)
        (root/'merged-model/tokenizer.model').write_bytes(b'not in base contract')
        with self.assertRaisesRegex(ValueError,'unexpected output'): verify(root)

    def test_doctor_runtime_change_rejected(self):
        root=self.prepared('ta'); doctor(root,'cpu')
        from pmb.common import runtime
        changed=runtime('cpu') | {'torch':'changed'}
        with patch('pmb.engine.runtime',return_value=changed):
            with self.assertRaisesRegex(ValueError,'doctor and merge runtime'): merge(root,['cpu'],subprocesses=False)

    def test_unreceipted_crash_recomputed_without_overwrite(self):
        root=self.prepared('ta'); doctor(root,'cpu'); merge(root,['cpu'],limit=1,subprocesses=False)
        receipt=next((root/'receipts').glob('*.json')); data=read(receipt)
        path=root/'merged-model'/data['file']; timestamp=path.stat().st_mtime_ns
        receipt.unlink()
        merge(root,['cpu'],subprocesses=False)
        self.assertEqual(timestamp,path.stat().st_mtime_ns)
        verify(root)


if __name__=='__main__': unittest.main()
