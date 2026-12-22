import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from smb.common import ROOT
from smb.kernels import Moments, esm_basis, esm_merge, regmean_merge


def reference_functions(filename, names):
    source=ast.parse((ROOT/'reference'/filename).read_text())
    module=ast.Module(body=[node for node in source.body if isinstance(node,ast.FunctionDef) and node.name in names],type_ignores=[])
    # Execute only reviewed pinned mathematical functions, not imports/CLI/model loaders.
    scope={'torch':torch,'Tensor':torch.Tensor,'List':list}
    exec(compile(module,str(filename),'exec'),scope)
    return scope


class Kernels(unittest.TestCase):
    def setUp(self): torch.manual_seed(913); torch.set_num_threads(1)

    def test_regmean_official_parity_three_alphas(self):
        reference=reference_functions('regmean.py',{'reduce_non_diagonal_elements','regmean_params_merge'})
        ws=[torch.randn(5,7) for _ in range(2)]
        xs=[torch.randn(31,7) for _ in range(2)]; gs=[x.T@x/x.shape[0] for x in xs]
        for alpha in (0.,.3,1.):
            expected=reference['regmean_params_merge'](ws,gs,alpha)
            torch.testing.assert_close(regmean_merge(ws,gs,alpha),expected,rtol=2e-5,atol=2e-6)

    def test_regmean_not_simple_average(self):
        ws=[torch.eye(2),3*torch.eye(2)]; gs=[torch.diag(torch.tensor([1.,9.])),torch.diag(torch.tensor([9.,1.]))]
        torch.testing.assert_close(regmean_merge(ws,gs),torch.diag(torch.tensor([2.8,1.2])))

    def test_unobserved_coordinates_explicit_mean(self):
        ws=[torch.randn(3,4) for _ in range(2)]; gs=[torch.zeros(4,4) for _ in range(2)]
        torch.testing.assert_close(regmean_merge(ws,gs),(ws[0]+ws[1])/2)

    def test_singular_active_system_not_silently_damped(self):
        with self.assertRaises(torch.linalg.LinAlgError): regmean_merge([torch.ones(1,2)]*2,[torch.ones(2,2)]*2,1.)

    def test_nonfinite_rejected(self):
        with self.assertRaises(ValueError): regmean_merge([torch.ones(1,2)]*2,[torch.full((2,2),float('nan'))]*2)

    def test_moments_streaming_equal_direct(self):
        x=torch.randn(19,8); m=Moments(8,'cpu')
        m.add(x[:7]); m.add(x[7:])
        torch.testing.assert_close(m.mean(),x.T@x/19)

    def test_basis_matches_official_uncentered_svd(self):
        ref=reference_functions('essential_subspace_decomposition.py',{'_compute_esd'})['_compute_esd']
        for out,inp in ((6,8),(12,4)):
            delta=torch.randn(out,inp); x=torch.randn(41,inp)+2
            y=x@delta.T; ev,p=ref(y)
            mode='input' if inp<=out else 'output'; moment=x.T@x if mode=='input' else y.T@y
            got_p,got_ev=esm_basis(delta,moment,41,mode); k=got_p.shape[1]
            torch.testing.assert_close(got_ev,ev[:k],rtol=3e-5,atol=4e-5)
            torch.testing.assert_close(got_p@got_p.T,p[:,:k]@p[:,:k].T,rtol=2e-4,atol=2e-4)

    def test_esm_retries_nonfinite_eigenvectors_in_double(self):
        original_eigh = torch.linalg.eigh
        calls = []

        def nonfinite_in_single(matrix):
            calls.append(matrix.dtype)
            eigenvalues, eigenvectors = original_eigh(matrix)
            if matrix.dtype == torch.float32:
                eigenvectors.fill_(float('nan'))
            return eigenvalues, eigenvectors

        for output_size, input_size in ((12, 4), (4, 8)):
            delta = torch.randn(output_size, input_size)
            inputs = torch.randn(29, input_size)
            outputs = inputs.double() @ delta.double().T
            mode = 'input' if output_size >= input_size else 'output'
            values = inputs if mode == 'input' else outputs.float()
            calls.clear()
            with patch.object(torch.linalg, 'eigh', side_effect=nonfinite_in_single):
                basis, spectrum = esm_basis(delta, values.T @ values, len(inputs), mode, 3)
            self.assertEqual(calls, [torch.float32, torch.float64])
            reference_values, reference_basis = original_eigh(outputs.T @ outputs / (len(inputs)-1))
            rank = basis.shape[1]
            reference_basis = reference_basis[:, -rank:]
            torch.testing.assert_close(spectrum.double(), reference_values[-rank:].flip(0), atol=2e-5, rtol=2e-5)
            torch.testing.assert_close((basis @ basis.T).double(), reference_basis @ reference_basis.T, atol=1e-5, rtol=1e-5)

    def test_esm_rejects_damaged_moments_and_skips_zero_displacement(self):
        delta = torch.eye(4)
        with self.assertRaisesRegex(ValueError, 'nonfinite ESD input moment'):
            esm_basis(delta, torch.full((4,4), float('nan')), 8, 'output')
        with patch.object(torch.linalg, 'eigh', side_effect=AssertionError('unexpected decomposition')):
            basis, spectrum = esm_basis(torch.zeros_like(delta), torch.eye(4), 8, 'input')
        self.assertEqual(basis.shape, (4, 0))
        self.assertEqual(spectrum.numel(), 0)

    def test_esm_official_static_operator_and_layer_scaling(self):
        reference=reference_functions('esm_utils.py',{'esm_merge'})['esm_merge']
        keys=['visual.transformer.resblocks.0.mlp.c_fc.weight','visual.transformer.resblocks.1.mlp.c_fc.weight']
        tv={name:SimpleNamespace(vector={}) for name in ('a','b')}; principal={name:{} for name in tv}
        ours={}
        for key in keys:
            ds=[torch.randn(6,8)*(.2+i) for i in range(2)]; ps=[]; es=[]
            for name,d in zip(tv,ds):
                x=torch.randn(23,8); y=x@d.T; _,s,v=torch.linalg.svd(y,full_matrices=False)
                p=v.T; ev=s.square()/22
                tv[name].vector[key]=d; principal[name][key]={'eigenvectors':p,'eigenvalues':ev}
                ps.append(p[:,:3]); es.append(ev[:3])
            ours[key]=esm_merge(ds,ps,es)
        mean=torch.stack([v.norm() for v in ours.values()]).mean()
        ours={key:value*(value.norm()/mean).square() for key,value in ours.items()}
        with patch.object(torch.Tensor,'cuda',lambda self,*args,**kwargs:self):
            expected=reference(tv,SimpleNamespace(DATASETS=['a','b'],device='cpu'),None,principal)
        for key in keys:
            # Norm(P.T @ delta) == norm(delta) algebraically; FP32 SVD and
            # reordered moments are not bitwise identical near small singulars.
            self.assertLess(float((ours[key]-expected[key]).norm()/expected[key].norm()),1e-4)
            torch.testing.assert_close(ours[key],expected[key],rtol=1e-3,atol=5e-4)

    def test_esm_zero_update_does_not_invent_direction(self):
        zeros=[torch.zeros(4,6)]*2
        actual=esm_merge(zeros,[torch.eye(4)[:,:2]]*2,[torch.zeros(2)]*2)
        self.assertEqual(actual.count_nonzero(),0)

    def test_esm_rectangular_rank_capped(self):
        d=torch.randn(16,4); x=torch.randn(11,4)
        p,e=esm_basis(d,x.T@x,11,'input')
        self.assertEqual(p.shape,(16,4)); self.assertEqual(e.shape,(4,))


if __name__=='__main__': unittest.main()
