import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from PIL import Image
from safetensors.torch import load_file,save_file
from smb.common import read,write,sha
from smb.engine import prepare,doctor,merge,smoke,verify
from smb.kernels import esm_basis,esm_merge,regmean_merge
from fixtures import fixture,inputs


class MultiExpert(unittest.TestCase):
    def test_two_and_five_expert_block_replay_export(self):
        for n in (2,5):
            for method in ('esm','regmean-plusplus'):
                with self.subTest(n=n,method=method),tempfile.TemporaryDirectory() as tmp:
                    root=Path(tmp).resolve(); cfg,_=fixture(root); cfg['experts']=[]; cfg['training_sources']={}
                    base=load_file(root/'base/model.safetensors')
                    for i in range(n):
                        role='expert_'+str(i); folder=root/role; folder.mkdir()
                        for f in ('config.json','generation_config.json'): (folder/f).write_bytes((root/'base'/f).read_bytes())
                        save_file({k:v+.002*(i+1)*torch.randn_like(v) for k,v in base.items()},str(folder/'model.safetensors'))
                        cfg['experts'].append({'id':role,'role':role,'path':str(folder)})
                        cfg['training_sources'][role]=str(root/(role+'.jsonl'))
                    rows = []
                    for i, expert in enumerate(cfg['experts']):
                        role = expert['role']
                        image = root / f'{role}.png'
                        Image.new('RGB', (8, 8), (i, 0, 0)).save(image)
                        rows.append({'id':role+'_1','role':role,'images':[str(image)],
                                     'image_sha256':{str(image):sha(image)},'reference_answer_consumed':False})
                    data=(rows,{r['id']:inputs() for r in rows})
                    cfg['export_name']='chosen-output'; config=root/'multi.json'; write(config,cfg)
                    run=root/'state'
                    with patch('smb.engine.shutil.disk_usage',return_value=SimpleNamespace(free=1024**4)):
                        prepare(config,method,run,fixture=data); doctor(run,'cpu')
                        merge(run,'cpu',limit=1); checksum=sha(run/'run.json')
                        first=sha(run/'blocks/000/weights.safetensors')
                        merge(run,'cpu'); verify(run); result=smoke(run,'cpu')
                        self.assertEqual(result['status'],'ENGINEERING_READY_FOR_USER_EVALUATION')
                        self.assertEqual(first,sha(run/'blocks/000/weights.safetensors'))
                        self.assertEqual(checksum,sha(run/'run.json'))
                        self.assertTrue((root/'chosen-output/_SUCCESS.json').exists())

    def test_five_expert_regmean_matches_independent_normal_equation(self):
        torch.manual_seed(7); ws=[torch.randn(4,6) for _ in range(5)]
        xs=[torch.randn(50,6) for _ in ws]; gs=[x.T@x/len(x) for x in xs]
        adjusted=[.3*g+.7*torch.diag(g.diagonal()) for g in gs]
        expected=torch.linalg.solve(sum(adjusted).double(),sum(g@w.T for g,w in zip(adjusted,ws)).double()).T
        torch.testing.assert_close(regmean_merge(ws,gs).double(),expected,rtol=1e-5,atol=1e-6)

    def test_esm_rank_is_n_dependent_and_multiplier_is_constant(self):
        torch.manual_seed(9); ds=[torch.randn(15,12) for _ in range(5)]
        ps=[]; es=[]
        for d in ds:
            x=torch.randn(30,12); y=x@d.T
            p,e=esm_basis(d,y.T@y,len(x),'output',5); self.assertEqual(p.shape[1],3)
            ps.append(p); es.append(e)
        # Independent literal pinned ViT recipe, including constant 2 for N=5.
        norms=torch.stack([d.norm() for d in ds]); us=[]; vs=[]
        for d,p,e,n in zip(ds,ps,es,norms):
            s=(e/e.mean()).pow(.15); s/=s.mean(); us.append(p*s); vs.append((p.T@d)*n.square()*s[:,None])
        u=torch.cat(us,1); v=torch.cat(vs,0)/norms.mean().square(); vn=v.norm(dim=0)
        v=v*(vn/vn.mean()).square()
        def polar(x):
            a,s,b=torch.linalg.svd(x,full_matrices=False); return a@b*s.mean()
        torch.testing.assert_close(esm_merge(ds,ps,es),2*polar(u)@polar(v),rtol=1e-5,atol=1e-5)


if __name__=='__main__': unittest.main()
