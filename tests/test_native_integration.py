import ast, contextlib, io, json, shutil, tempfile, unittest, sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from safetensors.torch import save_file
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from core import baseline as b

class Integration(unittest.TestCase):
    def setUp(self):
        data_dir = tempfile.TemporaryDirectory()
        self.addCleanup(data_dir.cleanup)
        self.data = {name: str((Path(data_dir.name) / f'{name}.jsonl').resolve()) for name in ('A','B')}
        for filename in self.data.values():
            Path(filename).write_text('{}\n', encoding='utf-8')

    def args(self,method):
        return SimpleNamespace(method=method,expert=['A=/models/a','B=/models/b'],experts_json=None,
            base='/models/base',output=str(Path('/tmp/new-unified/model').resolve()),data=[f'{k}={v}' for k,v in self.data.items()] if method=='regmean' else None,
            samples_per_expert=None,seed=42,base_provenance='',confirm_shared_base=True,
            wudi_output=None,regmean_alpha=None)

    def test_routes_and_commands(self):
        for method in ['wudi','regmean']:
            req=b.request(self.args(method));cfg=b.config_for(req);cmd=b.native_command(req,'/tmp/work-test')
            self.assertEqual(b.backend_for(method),'pmb' if method=='wudi' else 'smb')
            self.assertEqual(cfg['settings']['scale'],1)
            self.assertEqual(cmd[2],str((b.WUDI if method=='wudi' else b.REGMEAN)/'runner.py'))
            if method=='regmean':
                self.assertEqual(req['samples_per_expert'],256)
                self.assertEqual(cfg['settings']['alpha'],.1)
                self.assertEqual(cfg['training_sources'],self.data)
            else:self.assertNotIn('--data',cmd)

    def test_invalid_requests(self):
        for change in [dict(wudi_output="/models/old-wudi"),dict(regmean_alpha=2),dict(data=['A=/data/a'])]:
            args=self.args('regmean')
            for k,v in change.items():setattr(args,k,v)
            with self.assertRaises(ValueError):b.request(args)
        args=self.args('wudi');args.wudi_output='/models/wudi'
        with self.assertRaises(ValueError):b.request(args)

    def test_other_methods_unchanged(self):
        for method,backend in [('mean','pmb'),('optmerge','pmb'),('esm','smb'),('regmean-plusplus','smb'),('expert-merging-plus','empp')]:
            self.assertEqual(b.backend_for(method),backend)

    def test_independent_regmean(self):
        req=b.request(self.args('regmean'))
        self.assertIsNone(req['wudi_output'])
        self.assertIn('parameter_scope_policy',b.config_for(req))

    def fixture(self,p):
        p.mkdir();(p/'config.json').write_text('{"model_type":"fixture"}')
        save_file({'weight':torch.eye(3)},str(p/'model.safetensors'))

    def test_output_and_ambiguous_resume(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);self.fixture(p/'base');self.fixture(p/'out')
            (p/'out/wudi_run_manifest.json').write_text('{}')
            req={'method':'wudi','base':str(p/'base'),'output':str(p/'out'),'run':str(p/'run')}
            report=b.verify_output(req);self.assertEqual(report['tensor_count'],1)
            owner=p/'run';(owner/'state').mkdir(parents=True)
            (owner/'state/started.json').write_text('{}')
            with patch.object(b.subprocess,'run') as launch:
                with self.assertRaisesRegex(ValueError,'no success receipt'):b.run_native(req,list(range(8)))
                launch.assert_not_called()
            save_file({'weight':torch.full((3,3),float('nan'))},str(p/'out/model.safetensors'))
            with self.assertRaisesRegex(ValueError,'Non-finite'):b.verify_output(req)

    def test_adapter_dispatch_export_cleanup(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);self.fixture(p/'base');owner=p/'run';owner.mkdir()
            (owner/'request.json').write_text('{}');(owner/'config.json').write_text('{}')
            req=b.request(self.args('wudi'));req.update(base=str(p/'base'),run=str(owner),output=str(owner/'model'))
            calls=[]
            def run(cmd,**kw):
                calls.append((cmd,kw))
                if cmd[2]==str(b.WUDI/'runner.py'):
                    self.fixture(owner/'model');(owner/'model/wudi_run_manifest.json').write_text('{}')
                return SimpleNamespace(returncode=0)
            with patch.object(b.subprocess,'run',side_effect=run),patch.object(b.shutil,'disk_usage',return_value=SimpleNamespace(free=10**15)):
                b.run_native(req,[3,1])
                count=len(calls);b.run_native(req,[3,1]);self.assertEqual(len(calls),count)
            self.assertEqual(calls[-1][1]['env']['CUDA_VISIBLE_DEVICES'],'3,1')
            cmd=calls[-1][0];self.assertEqual(cmd[cmd.index('--num_gpus')+1],'2')
            scratch=Path(json.loads((owner/'state/started.json').read_text())['scratch'])
            self.assertFalse(scratch.exists())
            self.assertFalse(json.loads((owner/'DELIVERY.json').read_text())['inference_smoke_tested'])

    def test_regmean_numerics(self):
        sys.path.insert(0,str(b.REGMEAN))
        from runner import solve
        w1=torch.tensor([[1.,2.],[3.,4.]])
        w2=w1+2
        out=solve([w1,w2],[torch.eye(2),torch.eye(2)],.1,device='cpu')
        torch.testing.assert_close(out,((w1+w2)/2).bfloat16(),rtol=0,atol=0)
        grams=[torch.diag(torch.tensor([1.,0.]))]*2
        out=solve([w1,w2],grams,.1,device='cpu',base=w1)
        torch.testing.assert_close(out[:,1],w1[:,1].bfloat16(),rtol=0,atol=0)

    def test_wudi_cpu_solver(self):
        tree=ast.parse((b.WUDI/'runner.py').read_text())
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='merge_one_matrix')
        class CPU(ast.NodeTransformer):
            def visit_Call(self,node):
                node=self.generic_visit(node)
                if isinstance(node.func,ast.Attribute) and node.func.attr=='cuda':return node.func.value
                return node
        ns={'torch':torch,'time':__import__('time'),'json':json}
        exec(compile(ast.fix_missing_locations(CPU().visit(ast.Module(body=[fn],type_ignores=[]))),'wudi_cpu','exec'),ns)
        with patch('torch.cuda.current_device',return_value=0),patch('torch.cuda.synchronize'),patch('torch.cuda.max_memory_allocated',return_value=0),contextlib.redirect_stdout(io.StringIO()):
            torch.manual_seed(3);values=(torch.randn(4,4,4)*.1).bfloat16()
            out=ns['merge_one_matrix']('x',values,iter_num=3)
            self.assertEqual(out.shape,(4,4));self.assertTrue(torch.isfinite(out).all())
            zero=ns['merge_one_matrix']('x',torch.zeros_like(values),iter_num=3)
            self.assertEqual(torch.count_nonzero(zero),0)
