import os
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from fixtures import fixture, inputs
from smb import engine, parallel, adapter
from smb.common import read, write
from core.checkpoint_audit.checkpoints import load_inputs


class Dispatch(unittest.TestCase):
    def test_ids_and_operator_coverage(self):
        self.assertEqual(parallel.parse_gpus('7,2,5'),['cuda:7','cuda:2','cuda:5'])
        for bad in ('','1,1','1,01','-1','cpu','1,','1, 2'):
            with self.assertRaises(ValueError): parallel.parse_gpus(bad)
        for lanes in (1,2,3,8):
            jobs=parallel.collection_plan({'linear_keys':['a','b','c','d']},['x','y','z'],lanes)
            for role in ('x','y','z'):
                self.assertCountEqual([k for r,keys,_ in jobs if r==role for k in keys],['a','b','c','d'])
                self.assertEqual(sum(keep for r,_,keep in jobs if r==role),1)

    def test_lane_isolation_failure_and_shutdown(self):
        with patch.object(adapter,'load_model',side_effect=lambda cfg,device:object()):
            pool=parallel.Replicas({},['cpu']*3)
            try:
                result=pool.map(lambda model,device,x:(id(model),x),range(9))
                self.assertEqual(len({r[0] for r in result}),3)
                self.assertEqual([r[1] for r in result],list(range(9)))
                with self.assertRaisesRegex(RuntimeError,'injected'):
                    pool.map(lambda m,d,x:(_ for _ in ()).throw(RuntimeError('injected')),range(4))
            finally:pool.close()
            self.assertEqual(pool.models,[]);self.assertEqual(pool.executors,[])


class Equivalence(unittest.TestCase):
    def case(self,method,devices,expected_scope=None):
        # Use the same frozen inputs and weights for both runners.
        with tempfile.TemporaryDirectory(prefix='smb-parallel-') as tmp:
            root=Path(tmp).resolve();cfg,data=fixture(root)
            rows,values=data
            # Distinct inputs, >1 sample per role. Samples stay ordered per matrix.
            rows=rows+[dict(r,id=r['id']+'_2') for r in rows]
            values={r['id']:inputs() for r in rows}
            for i,r in enumerate(rows): values[r['id']]['pixel_values']=values[r['id']]['pixel_values']+i*.03
            cfg['samples_per_domain']=2;cfg['sampling_pool_per_domain']=2
            (root/'config.json').unlink();write(root/'config.json',cfg)
            with patch('smb.engine.shutil.disk_usage',return_value=SimpleNamespace(free=2**40)):
                state=engine.prepare(root/'config.json',method,root/'single',fixture=(rows,values))
                other=engine.prepare(root/'config.json',method,root/'multi',fixture=(rows,values))
            from core.parameter_scope import preset
            expected = expected_scope or preset('with-vision', method)
            self.assertEqual(state['config']['parameter_scope_policy'], expected)
            self.assertEqual(other['config']['parameter_scope_policy'], expected)
            if not expected['solve_external_tables']:
                self.assertFalse(any(b.get('table') for b in state['blocks']))
                for row in state['scope']:
                    if any(name in row['key'] for name in ('embed_tokens', 'lm_head', 'norm', 'bias')):
                        self.assertEqual(row['action'], 'copy_base', row['key'])
            readers=load_inputs(cfg);model=adapter.load_model(cfg,devices[0])
            engine.run_blocks(root/'single',state,model,readers,devices[0]);del model
            pool=parallel.Replicas(cfg,devices)
            try:
                self.assertFalse(parallel.run_blocks(root/'multi',other,pool,readers,limit=1))
            finally: pool.close()
            pool=parallel.Replicas(cfg,devices)
            try: self.assertTrue(parallel.run_blocks(root/'multi',other,pool,readers))
            finally: pool.close()
            for block in state['blocks']:
                left,lrec=engine.checked_block(root/'single',state,block)
                right,rrec=engine.checked_block(root/'multi',other,block)
                for key in left:
                    torch.testing.assert_close(left[key],right[key],rtol=0,atol=0)
                    for field in ('token_counts', 'prompt_counts', 'rule'):
                        self.assertEqual(lrec['metrics'][key].get(field), rrec['metrics'][key].get(field))
            engine.export(root/'single',state,readers);engine.export(root/'multi',other,readers)
            self.assertEqual(read(root/'single/merged-model/merge_manifest.json')['files'],
                             read(root/'multi/merged-model/merge_manifest.json')['files'])

    def test_cpu_ordered_blocks_resume_exact(self):
        for method in ('esm','regmean-plusplus'):
            for lanes in (2,3):
                with self.subTest(method=method,lanes=lanes):self.case(method,['cpu']*lanes)

    def test_old_scope_exact(self):
        from core.parameter_scope import preset
        old_scope = dict(preset('with-vision', 'esm'),
                         exclude_regex=['.*embed_tokens.*', '.*lm_head.*', '.*norm.*', '.*bias.*'],
                         expert_mean_keys=[], solve_external_tables=False)
        with patch.dict(os.environ, {'MERGE_PARAMETER_SCOPE_JSON': json.dumps(old_scope)}):
            for method in ('esm', 'regmean-plusplus'):
                with self.subTest(method=method):
                    self.case(method, ['cpu']*3, expected_scope=old_scope)

    @unittest.skipUnless(os.environ.get('SMB_TEST_GPUS'),'opt-in tiny real GPU test')
    def test_gpu_exact(self):
        devices=parallel.parse_gpus(os.environ['SMB_TEST_GPUS'])
        self.assertGreaterEqual(len(devices),2)
        for method in ('esm','regmean-plusplus'):
            with self.subTest(method=method): self.case(method,devices)

if __name__=='__main__':unittest.main()
