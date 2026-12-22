import argparse,importlib.util,json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('merge_launcher',ROOT/'scripts/merge.py');launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)
class DatasetTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name).resolve()
  self.data=self.root/'custom.jsonl';self.data.write_text(('{}\n'*300)+'\n')
  self.small=self.root/'small.jsonl';self.small.write_text('{}\n'*32)
  self.cfg=self.root/'launcher.json';self.cfg.write_text(json.dumps({'seed':42,'samples_per_expert':{'regmean':256,'regmean-plusplus':256,'calibflow':256,'esm':32,'expert-merging-plus':10},'pools':{'ocr':str(self.root)}}))
  (self.root/'train.jsonl').write_text('{}\n'*300)
  self.p1=patch.object(launcher,'CONFIG',self.cfg);self.p1.start()
  self.p2=patch.object(launcher.baseline,'package_identity',return_value='test');self.p2.start()
 def tearDown(self):self.p2.stop();self.p1.stop();self.tmp.cleanup()
 def args(self,method='regmean-plusplus',experts=None,datasets=None):
  return argparse.Namespace(baseline=method,base='/models/base',expert=experts or ['custom=/models/a','ocr=/models/b'],dataset=datasets or [],output='/plans/dataset-test/model',gpus='0,1,2,3,4,5,6,7',parameter_scope='with-vision')
 def test_custom_and_default(self):
  args=self.args(datasets=['CUSTOM='+str(self.data)]);req,sources,experts=launcher.prepare(args)
  self.assertEqual([s['samples'] for s in sources],[256,256]);self.assertEqual([s['source_kind'] for s in sources],['explicit','default_pool'])
  self.assertEqual(sources[0]['pool_rows'],300)
  cmd=launcher.command(args,experts,sources,Path('/tmp/run/model'));self.assertIn('custom='+str(self.data),cmd)
  self.assertEqual(req['data']['custom'],str(self.data))
 def test_override_known(self):
  _,sources,_=launcher.prepare(self.args(datasets=['custom='+str(self.data),'ocr='+str(self.small)],method='esm'))
  self.assertEqual(sources[1]['path'],str(self.small));self.assertEqual(sources[1]['samples'],32)
 def test_exact_budget(self):
  for method,n in [('esm',32),('expert-merging-plus',10),('regmean',256),('regmean-plusplus',256),('calibflow',256)]:
   f=self.root/(method+'.jsonl');f.write_text('{}\n'*n)
   req,sources,_=launcher.prepare(self.args(method,datasets=['custom='+str(f)]))
   self.assertEqual(sources[0]['samples'],n)
   self.assertEqual(Path(sources[1]['path']).name,'train.jsonl')
   cfg=launcher.baseline.config_for(req)
   if method in ('esm','regmean-plusplus','calibflow'):self.assertEqual(cfg['sampling_pool_per_domain'],n)
 def test_calibflow_command_forwards_override_and_general_options(self):
  args=self.args('calibflow',datasets=['custom='+str(self.data)])
  args.samples_per_expert=12
  args.lambda_gen=1.0
  args.general_data=str(self.small)
  args.general_samples=16
  args.calibflow_reweight_mode='smooth_tanh'
  args.cads_gram_cache=str(self.root/'cache')
  req,sources,experts=launcher.prepare(args)
  self.assertEqual(req['samples_per_expert'],12)
  cmd=launcher.command(args,experts,sources,Path('/plans/run/model'))
  for key,value in [('--samples-per-expert','12'),('--lambda-gen','1.0'),
                    ('--general-data',str(self.small)),('--general-samples','16'),
                    ('--calibflow-reweight-mode','smooth_tanh'),('--cads-gram-cache',args.cads_gram_cache)]:
   self.assertEqual(cmd[cmd.index(key)+1],value)
 def test_invalid_mapping(self):
  for data in [[],['custom='+str(self.data),'CUSTOM='+str(self.data)],['typo='+str(self.data)],['custom=relative.jsonl'],['custom='+str(self.root/'missing')]]:
   with self.subTest(data=data),self.assertRaises(ValueError):launcher.prepare(self.args(datasets=data))
 def test_short_pool(self):
  with self.assertRaisesRegex(ValueError,'requires 256'):launcher.prepare(self.args(datasets=['custom='+str(self.small)]))
 def test_datafree(self):
  launcher.prepare(self.args(method='ta'))
  with self.assertRaisesRegex(ValueError,'data-free'):launcher.prepare(self.args(method='ta',datasets=['custom='+str(self.data)]))
if __name__=='__main__':unittest.main()
