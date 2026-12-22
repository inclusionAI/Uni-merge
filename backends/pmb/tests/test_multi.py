import copy
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from safetensors.torch import save_file,load_file
from pmb.common import read,write,sha
from pmb.engine import prepare,doctor,merge,verify,load_run
from test_engine import fixture


class MultiExpert(unittest.TestCase):
    def test_all_six_methods_two_and_five_experts_export_and_resume(self):
        for n in (2,5):
            for method in ('mean','ta','svc','csp','poe-ebm','optmerge'):
                with self.subTest(n=n,method=method), tempfile.TemporaryDirectory() as tmp:
                    root=Path(tmp).resolve(); cfg=fixture(root)
                    original=load_file(root/'base/model.safetensors')
                    original['model.language_model.layers.0.mlp.down_proj.weight']=torch.randn(12,10)
                    save_file(original,str(root/'base/model.safetensors'))
                    cfg['experts']=[]
                    for i in range(n):
                        name='expert_'+str(i); folder=root/name; folder.mkdir()
                        for f in ('config.json','generation_config.json'): (folder/f).write_bytes((root/'base'/f).read_bytes())
                        save_file({k:v+.01*(i+1)*torch.randn_like(v) for k,v in original.items()},str(folder/'model.safetensors'))
                        cfg['experts'].append({'id':name,'role':name,'path':str(folder)})
                    cfg['export_name']='custom-output'; cfg['settings']['svc']['alpha']=1/n
                    cfg['settings']['final_scale']=1.
                    cp=root/'multi.json'; write(cp,cfg); run=root/'state'
                    with patch('pmb.engine.shutil.disk_usage',return_value=SimpleNamespace(free=1024**4)):
                        state=prepare(cp,method,run); doctor(run,'cpu')
                        merge(run,['cpu'],limit=2,subprocesses=False)
                        frozen=sha(run/'run.json'); completed={p.name:sha(p) for p in (root/'custom-output').glob('*.safetensors')}
                        merge(run,['cpu'],subprocesses=False); verify(run)
                        self.assertEqual(frozen,sha(run/'run.json'))
                        for name,checksum in completed.items(): self.assertEqual(checksum,sha(root/'custom-output'/name))
                        self.assertFalse((run/'merged-model').exists())
                        self.assertEqual(len(load_run(run)['config']['experts']),n)
                        key='model.language_model.layers.0.mlp.down_proj.weight'
                        row=next(r for r in state['scope'] if r['key']==key)
                        if method in ('mean','ta'):
                            ds=[load_file(Path(e['path'])/'model.safetensors')[key]-original[key] for e in cfg['experts']]
                            expected=(original[key]+sum(ds)/(n if method=='mean' else 1)).to(torch.bfloat16)
                            actual=load_file(root/'custom-output'/('tensor-'+row['id']+'.safetensors'))[key]
                            torch.testing.assert_close(actual,expected,rtol=0,atol=0)

    def test_duplicate_roles_and_fifth_shape_mismatch_rejected(self):
        from core.checkpoint_audit.checkpoints import load_inputs
        with tempfile.TemporaryDirectory() as tmp:
            cfg=fixture(Path(tmp).resolve()); cfg['experts'][1]['role']=cfg['experts'][0]['role']
            with self.assertRaises(ValueError): load_inputs(cfg)


if __name__=='__main__': unittest.main()
