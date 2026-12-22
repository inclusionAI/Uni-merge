import argparse
import tempfile
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from core import baseline as b


def args(method='svc',n=5):
    return argparse.Namespace(method=method,base='/models/base',expert=[f'e{i}=/models/e{i}' for i in range(n)],
       experts_json=None,output=str(b.ONLINE/f'runs/baselines/{method}/case01/my-model'),data=[],
       samples_per_expert=None,seed=42,base_provenance='',confirm_shared_base=True,wudi_output=None,regmean_alpha=None)


class Interface(unittest.TestCase):
    def test_all_methods_two_and_five(self):
        self.assertEqual(len(b.METHODS), 18)
        with tempfile.TemporaryDirectory() as td:
            dfiles = []
            for i in range(5):
                df = Path(td).resolve() / f'e{i}.jsonl'
                df.write_text('{}\n', encoding='utf-8')
                dfiles.append(df)
            for n in (2,5):
                for method in b.METHODS:
                    a=args(method,n)
                    if method in b.SAMPLES: a.data=[f'e{i}={dfiles[i]}' for i in range(n)]
                    req=b.request(a); cfg=b.config_for(req)
                    self._check_cfg(cfg, req, method, n)
                    continue
        return

    def _check_cfg(self, cfg, req, method, n):
        self.assertEqual(len(cfg['experts']),n)
        self.assertEqual({e['role'] for e in cfg['experts']},{f'e{i}' for i in range(n)})
        if method in b.SAMPLES: self.assertEqual(req['samples_per_expert'],b.SAMPLES[method])
        self.assertNotIn('perception',repr(cfg)); self.assertNotIn('/mnt/',repr(cfg))

    def test_no_missing_data_or_stale_data(self):
        a=args('esm')
        with self.assertRaises(ValueError): b.request(a)
        a=args(); a.data=['e0=/data/a']
        with self.assertRaises(ValueError): b.request(a)

    def test_source_and_output_guards(self):
        for change in ({'expert':['one=/models/x','one=/models/y']},
                       {'expert':['one=/models/x','two=/models/x']},
                       {'output':'/models/base/merged'}, {'expert':['base=/models/a','x=/models/x']},
                       {'output':'/tmp/new-run/state'}):
            a=args()
            for k,v in change.items(): setattr(a,k,v)
            with self.assertRaises(ValueError): b.request(a)

    def test_symlink_and_no_metadata_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve(); (root/'alias').symlink_to(root/'x')
            with self.assertRaises(ValueError): b.clean(root/'alias/file')
            b.immutable(root/'v.json',{'x':1}); b.immutable(root/'v.json',{'x':1})
            with self.assertRaises(ValueError): b.immutable(root/'v.json',{'x':2})

    def test_gpu_mapping_is_explicit_and_duplicates_fail(self):
        self.assertEqual(b.gpus('0,7,15'),[0,7,15])
        with self.assertRaises(ValueError): b.gpus('0,0')

    def test_generic_input_does_not_consume_answer_or_rewrite_question(self):
        import sys
        sys.path.insert(0,str(b.PACKAGE/'backends/smb'))
        from smb.data import input_record
        question='识别文字并保留大小写。'
        r=input_record({'images':['/images/a.png'],'question':question,'answer':'SECRET'},'x','/d',1)
        self.assertEqual(r['question'],question); self.assertNotIn('SECRET',repr(r))
        with self.assertRaises(ValueError): input_record({'images':['/a'],'messages':[{'role':'system','content':'do not drop'}]},'x','/d',2)

    def test_actual_orchestration_sequences_include_every_expert(self):
        for method in b.METHODS:
            with self.subTest(method=method),tempfile.TemporaryDirectory() as tmp:
                owner=(Path(tmp)/'run').resolve(); data_dir=(Path(tmp)/'data').resolve(); data_dir.mkdir()
                a=args(method)
                if method in b.SAMPLES:
                    for i in range(5): (data_dir/f'e{i}.jsonl').write_text('{}\n', encoding='utf-8')
                    a.data=[f'e{i}={data_dir}/e{i}.jsonl' for i in range(5)]
                req=b.request(a); owner.mkdir(); req['run']=str(owner);req['output']=str(owner/'model')
                if method=='prodistill':
                    with patch.object(b,'run_prodistill') as runner:
                        b.execute(req,[1,2])
                        runner.assert_called_once_with(req,[1,2])
                    continue
                if method in {'wudi','regmean'}:
                    with patch.object(b, 'run_native') as native:
                        b.execute(req,list(range(8))); native.assert_called_once_with(req,list(range(8)))
                    continue
                b.immutable(owner/'request.json',{'request':req}); calls=[]
                def stage(req,label,operation,extra=()):
                    calls.append((label,operation,list(extra)))
                    if label=='prepare':
                        (owner/'state').mkdir(exist_ok=True)
                        (owner/'state/run.json').write_text('{"audit":{"space_for_merge_bytes":1}}')
                with patch.object(b,'stage',side_effect=stage),patch.object(b.subprocess,'run'),patch.object(b,'package_identity',return_value='test'):
                    b.execute(req,[1,2])
                labels=[c[0] for c in calls]
                self.assertEqual(labels[0],'prepare'); self.assertEqual(labels[-1],'verify')
                self.assertIn('doctor',labels); self.assertIn('verify',labels)
                if method=='expert-merging-plus':
                    self.assertEqual({x for x in labels if x.startswith('teacher-')},{'teacher-e'+str(i) for i in range(5)})
                    self.assertLess(labels.index('stage1'),labels.index('stage2'))
                else: self.assertIn('merge',labels)
                self.assertTrue((owner/'DELIVERY.json').is_file())


if __name__=='__main__': unittest.main()
