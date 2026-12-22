import copy
import gc
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from transformers import Qwen3_5ForConditionalGeneration
import sys as _sys
_REPO = str(Path(__file__).resolve().parents[3])
if _REPO not in _sys.path:
    _sys.path.insert(0, _REPO)
from core.checkpoint_audit.checkpoints import load_inputs
from smb import adapter
from smb.common import read, save, sha, write
from smb.engine import prepare,doctor,merge,verify,smoke,load_run,validate_config,validate_encoded
from fixtures import fixture,inputs,tiny_config


class Adapter(unittest.TestCase):
    def test_block_replay_matches_native_multimodal_hybrid_forward(self):
        torch.manual_seed(79); torch.set_num_threads(1)
        cfg=tiny_config(); cfg._attn_implementation='eager'
        cfg.text_config._attn_implementation='eager'; cfg.vision_config._attn_implementation='eager'
        model=Qwen3_5ForConditionalGeneration(cfg).to(torch.bfloat16).eval().requires_grad_(False)
        names=['model.visual.blocks.0','model.visual.blocks.1','model.visual.merger',
               'model.language_model.layers.0','model.language_model.layers.1']
        expected={}; handles=[]
        for name in names:
            def hook(m,a,o,name=name): expected[name]=o.detach().clone()
            handles.append(model.get_submodule(name).register_forward_hook(hook))
        with torch.no_grad(): model.model(**adapter.gpu_inputs(inputs(),'cpu'),use_cache=False)
        for h in handles: h.remove()
        adapter.configure_calibration_attention(model)
        score_budget=patch.object(adapter, '_SCORE_TILE_BYTES', 1)
        score_budget.start()
        self.addCleanup(score_budget.stop)
        first_v=adapter.capture(model,names[0],inputs()); first_l=adapter.capture(model,names[3],inputs())
        current=first_v
        for i,name in enumerate(names):
            fam='vision' if i<2 else 'merger' if i==2 else 'language'
            if i==2: current={'h':current['h'],'kw':{}}
            if i==3: current=first_l
            current=adapter.replay(model,{'name':name,'family':fam},current)
            torch.testing.assert_close(current['h'],expected[name],rtol=0,atol=0)

    def test_query_tiles_preserve_padding_and_causal_mask(self):
        from transformers.models.qwen3_5.modeling_qwen3_5 import eager_attention_forward
        module=SimpleNamespace(num_key_value_groups=2,training=False)
        rng=torch.Generator().manual_seed(91)
        q=torch.randn(2,4,13,16,generator=rng)
        k=torch.randn(2,2,15,16,generator=rng)
        v=torch.randn(2,2,15,16,generator=rng)
        causal=torch.zeros(13,15).masked_fill(torch.ones(13,15).triu(1).bool(),float('-inf'))
        padding=torch.zeros(2,1,1,15);padding[...,12:]=float('-inf')
        for mask in (None,causal,padding,causal+padding):
            expected,_=eager_attention_forward(module,q,k,v,mask,0.25)
            with patch.object(adapter,'_SCORE_TILE_BYTES', 4*2*4*15*5):
                actual,weights=adapter.calibration_attention(module,q,k,v,mask,0.25)
            self.assertIsNone(weights)
            torch.testing.assert_close(actual,expected)

    def test_padded_inputs_are_rejected(self):
        value=inputs(); value['attention_mask'][0,-1]=0
        with self.assertRaises(ValueError): validate_encoded(value,'x',{'max_input_tokens':10})

    def test_labels_are_rejected(self):
        value=inputs(); value['labels']=value['input_ids']
        with self.assertRaises(ValueError): validate_encoded(value,'x',{'max_input_tokens':10})


class Engine(unittest.TestCase):
    def run_case(self,method):
        with tempfile.TemporaryDirectory(prefix='smb-tiny-') as tmp:
            root=Path(tmp).resolve(); cfg,data=fixture(root); run=root/'run'
            with patch('smb.engine.shutil.disk_usage',return_value=SimpleNamespace(free=1024**4)):
                state=prepare(root/'config.json',method,run,fixture=data)
                with self.assertRaises(FileExistsError): prepare(root/'config.json',method,run,fixture=data)
                self.assertEqual({b['family'] for b in state['blocks']},{'language','vision','merger'})
                self.assertTrue(any(r['key']=='model.visual.pos_embed.weight' and r['action']=='operator' for r in state['scope']))
                self.assertTrue(any(r['key']=='model.visual.blocks.0.norm1.weight' and r['action']=='mean_delta' for r in state['scope']))
                self.assertTrue(any(r['key']=='model.language_model.layers.0.linear_attn.in_proj_qkv.weight' and r['action']=='operator' for r in state['scope']))
                with self.assertRaises(FileNotFoundError): merge(run,'cpu')
                doctor(run,'cpu'); doctor(run,'cpu')
                result=merge(run,'cpu',limit=1)
                self.assertEqual(result['status'],'PARTIAL_BLOCK_RUN_NOT_EXPORTED')
                first=sha(run/'blocks/000/weights.safetensors')
                from smb.engine import collect as original_collect
                def causal_collect(model,block,cached,rows,*args,**kwargs):
                    if method=='regmean-plusplus':
                        for row in rows:
                            native=adapter.capture(model,block['name'],data[1][row['id']])
                            torch.testing.assert_close(cached[row['id']]['h'],native['h'],rtol=0,atol=0)
                    return original_collect(model,block,cached,rows,*args,**kwargs)
                with patch('smb.engine.collect',side_effect=causal_collect): merge(run,'cpu')
                self.assertEqual(first,sha(run/'blocks/000/weights.safetensors'))
                verify(run); merge(run,'cpu'); delivery=smoke(run,'cpu')
                self.assertEqual(delivery['status'],'ENGINEERING_READY_FOR_USER_EVALUATION')
                self.assertFalse(delivery['business_evaluated'])
                # Source byte identities survived all in-memory interventions.
                from smb.engine import snapshots
                self.assertEqual(snapshots(load_inputs(cfg),True),state['sources'])
                # A broken export must fail before an existing delivery is trusted.
                part=next((run/'merged-model').glob('*.safetensors'))
                with part.open('ab') as stream: stream.write(b'bad')
                with self.assertRaises(ValueError): verify(run)
                with self.assertRaises(ValueError): smoke(run,'cpu')
            gc.collect()

    def test_esm_full_tiny_vlm_resume_export_load(self): self.run_case('esm')
    def test_regmean_full_tiny_vlm_resume_export_load(self): self.run_case('regmean-plusplus')

    def test_esm_vocab_scope(self):
        from core.parameter_scope import preset, VOCAB_WEIGHTS
        import os
        no_vocab = dict(preset('with-vision', 'esm'), exclude_regex=['.*embed_tokens.*', '.*lm_head.*'], expert_mean_keys=[], solve_external_tables=False)
        for mode, pol in (('with-vision', preset('with-vision', 'esm')), ('no-vocab', no_vocab)):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ):
                root = Path(tmp)
                cfg, data = fixture(root)
                for row in data[0]: row['images'] = [row['id'] + '.png']
                cfg['parameter_scope_policy'] = pol
                config = root/'scope-config.json'
                write(config, cfg)
                state = prepare(config, 'esm', root/'run', fixture=data)
                rows = {row['key']:row for row in state['scope']}
                solved = {key for block in state['blocks'] for key in block['linear_keys']}
                self.assertFalse(solved & VOCAB_WEIGHTS)
                self.assertIn('model.visual.blocks.0.attn.qkv.weight', solved)
                readers = load_inputs(cfg)
                for key in VOCAB_WEIGHTS:
                    row = rows[key]
                    self.assertEqual(row['action'], 'expert_mean' if mode == 'with-vision' else 'copy_base')
                    expected = torch.stack([x.get(key).float() for x in readers[1:]]).mean(0) if mode=='with-vision' else readers[0].get(key)
                    torch.testing.assert_close(adapter.fallback_value(row,readers), expected.bfloat16(), rtol=0, atol=0)

    def test_config_and_input_tampering(self):
        with tempfile.TemporaryDirectory(prefix='smb-tamper-') as tmp:
            root=Path(tmp).resolve(); cfg,data=fixture(root); run=root/'run'
            with patch('smb.engine.shutil.disk_usage',return_value=SimpleNamespace(free=1024**4)):
                prepare(root/'config.json','esm',run,fixture=data)
            with (run/'inputs/perception_1.safetensors').open('ab') as stream: stream.write(b'x')
            with self.assertRaises(ValueError): load_run(run,inputs=True)
            wrong=copy.deepcopy(cfg); wrong['settings']['extra_knob']=0
            with self.assertRaises(ValueError): validate_config(wrong)

    def test_resumed_matches_uninterrupted_for_both_methods(self):
        for method in ('esm','regmean-plusplus'):
            with self.subTest(method=method),tempfile.TemporaryDirectory(prefix='smb-equivalence-') as tmp:
                root=Path(tmp).resolve(); cfg,data=fixture(root)
                with patch('smb.engine.shutil.disk_usage',return_value=SimpleNamespace(free=1024**4)):
                    for name in ('full','resumed'):
                        run=root/name; prepare(root/'config.json',method,run,fixture=data); doctor(run,'cpu')
                        if name=='resumed': merge(run,'cpu',limit=3)
                        merge(run,'cpu')
                    full=read(root/'full/merged-model/merge_manifest.json')['files']
                    resumed=read(root/'resumed/merged-model/merge_manifest.json')['files']
                    self.assertEqual(full,resumed)

    def test_block_tamper_rejected_before_resume(self):
        with tempfile.TemporaryDirectory(prefix='smb-block-tamper-') as tmp:
            root=Path(tmp).resolve(); cfg,data=fixture(root); run=root/'run'
            with patch('smb.engine.shutil.disk_usage',return_value=SimpleNamespace(free=1024**4)):
                prepare(root/'config.json','regmean-plusplus',run,fixture=data); doctor(run,'cpu'); merge(run,'cpu',limit=1)
                with (run/'blocks/000/weights.safetensors').open('ab') as stream: stream.write(b'tampered')
                with self.assertRaises(ValueError): merge(run,'cpu')


if __name__=='__main__': unittest.main()
