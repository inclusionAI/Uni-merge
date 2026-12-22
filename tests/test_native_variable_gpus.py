"""Variable-card partitions, physical-ID forwarding and real device workers."""
import importlib.util,json,os,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import torch
from safetensors.torch import save_file
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from core import baseline as runtime
def module(name,path):
    sys.path.insert(0,str(path.parent))
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def device_worker(method,rank,bucket,work,cfg):
    if method=='wudi':
        m=module('wudi_gpu',runtime.WUDI/'runner.py')
        m._worker(rank,str(work/f'shard{rank}.pt'),str(work),3)
    else:
        m=module('regmean_gpu',runtime.REGMEAN/'runner.py')
        with patch('transformers.AutoProcessor.from_pretrained',return_value=None):
            m.worker(rank,cfg,bucket)

class VariableGPUs(unittest.TestCase):
    def test_commands(self):
        req={'base':'/base','experts':[{'path':'/expert'}],'output':'/out'}
        for n in (1,2,3,8,16):
            for method,flag in [('wudi','--num_gpus'),('regmean','--num-gpus')]:
                cmd=runtime.native_command(dict(req,method=method),'/tmp/test',n)
                self.assertEqual(cmd[cmd.index(flag)+1],str(n))
        for ids in ([],[1,1],[-1]):
            with self.assertRaises(ValueError):runtime.run_native({},ids)

    def fixture(self,p):
        torch.manual_seed(29)
        names=[f'model.language_model.layers.{i}.mlp.up_proj.weight' for i in range(3)]
        for j,role in enumerate(['base','a','b']):
            d=p/role;d.mkdir()
            save_file({n:(torch.randn(4,4)*.1+j*.1).bfloat16() for n in names},str(d/'model.safetensors'))
            (d/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{n:'model.safetensors' for n in names}}))
        manifest=p/'scope.json';manifest.write_text(json.dumps({'policy':{},'solver_names':names}))
        return names,manifest

    def test_partition_coverage(self):
        r=module('regmean_partition',runtime.REGMEAN/'runner.py')
        w=module('wudi_partition',runtime.WUDI/'runner.py')
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);names,scope=self.fixture(p)
            for n in (1,2,3,8,16):
                _,b=r.partitions(p/'base',scope,num_gpus=n)
                for buckets in (b,w._shard(names,lambda _:16,n)):
                    self.assertEqual(len(buckets),n)
                    self.assertEqual(sorted(x for b in buckets for x in b),sorted(names))

    @unittest.skipUnless(os.environ.get('NATIVE_TEST_GPUS'),'opt-in GPU workers')
    def test_device_workers_equivalent(self):
        # Set CUDA_VISIBLE_DEVICES before importing torch in this subprocess.
        self.assertGreaterEqual(torch.cuda.device_count(),2)
        r=module('regmean_test',runtime.REGMEAN/'runner.py')
        w=module('wudi_test',runtime.WUDI/'runner.py')
        ctx=torch.multiprocessing.get_context('spawn')
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);names,scope=self.fixture(p)
            for method in ('wudi','regmean'):
                results=[]
                for count in (1,2):
                    work=p/f'{method}{count}';work.mkdir()
                    _,buckets=r.partitions(p/'base',scope,num_gpus=count)
                    cfg={'base':str(p/'base'),'experts':[str(p/'a'),str(p/'b')],
                         'work':str(work),'resume_from_grams':True,'alpha':.1}
                    if method=='wudi':
                        for rank,bucket in enumerate(buckets):
                            torch.save({n:torch.stack([r.tensor(p/e,r.index(p/e),n)-r.tensor(p/'base',r.index(p/'base'),n) for e in ('a','b')]) for n in bucket},work/f'shard{rank}.pt')
                    else:
                        for j in range(2):
                            d=work/'grams'/f'expert_{j}';d.mkdir(parents=True)
                            for n in names:torch.save({'gram':torch.eye(4)*(j+1),'count':4},d/r.filename(n))
                    procs=[ctx.Process(target=device_worker,args=(method,i,b,work,cfg)) for i,b in enumerate(buckets)]
                    for proc in procs:proc.start()
                    for proc in procs:
                        proc.join(90)
                        if proc.is_alive():proc.terminate();proc.join();self.fail('worker timed out')
                        self.assertEqual(proc.exitcode,0)
                    results.append({n:torch.load(work/(w._safe_name(n)+'.pt') if method=='wudi' else work/'merged'/r.filename(n),weights_only=True) for n in names})
                for n in names:torch.testing.assert_close(results[0][n],results[1][n],rtol=0,atol=0)
                # More workers than matrices: empty bucket must succeed without loading a model.
                if method=='regmean':r.worker(0,cfg,[])
if __name__=='__main__':unittest.main()
