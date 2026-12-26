import json
import unittest
from unittest.mock import patch
import torch
from smb.kernels import regmean_merge
from smb.numerics import POLICY, TOLERANCE, reference_solve, cpu_residual, device_residual


class Numerics(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1); torch.manual_seed(882)
        self.weights=[torch.randn(7,12) for _ in range(2)]
        x=[torch.randn(21,12) for _ in range(2)]
        self.grams=[a.T@a/len(a) for a in x]

    def equation(self):
        hs=[.3*g+.7*torch.diag(g.diagonal()) for g in self.grams]
        return sum(hs).double(),sum(h@w.T for h,w in zip(hs,self.weights)).double()

    def test_good_original_preserved_bit_exact(self):
        a,b=self.equation(); expected=torch.linalg.solve(a.float(),b.float()).T
        records=[]
        with patch('smb.numerics.reference_solve',side_effect=AssertionError('must keep fast path')):
            actual=regmean_merge(self.weights,self.grams,diagnostics=records.append)
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        self.assertEqual(records[-1]['solver'],'original_device_float32')

    def test_bad_fp32_solve_fixed_by_same_equation_reference(self):
        original=torch.linalg.solve; records=[]
        def faulty(a,b):
            result=original(a,b)
            return result+0.5 if a.dtype==torch.float32 else result
        with patch('torch.linalg.solve',side_effect=faulty):
            value=regmean_merge(self.weights,self.grams,diagnostics=records.append)
        a,b=self.equation()
        self.assertLess(cpu_residual(a,value.T,b),TOLERANCE)
        self.assertEqual(records[-1]['solver'],'cpu_float64_diagonally_equilibrated_solve')
        self.assertEqual(records[-1]['diagnosis'],'original_fp32_solution_failed_same_system_cpu64_check')
        json.dumps(records,allow_nan=False)

    def test_bad_device_residual_is_independently_diagnosed(self):
        records=[]
        with patch('smb.numerics.device_residual',return_value=.01):
            value=regmean_merge(self.weights,self.grams,diagnostics=records.append)
        self.assertEqual(records[-1]['diagnosis'],'original_device_residual_disagrees_with_cpu64_check')
        a,b=self.equation(); self.assertLess(cpu_residual(a,value.T,b),5e-4)
        self.assertEqual(records[-1]['policy']['relative_residual_tolerance'],5e-4)
        self.assertEqual(records[-1]['fallback_device_fp32_relative_residual_diagnostic_only'],.01)

    def test_nonfinite_old_solution_triggers_reference(self):
        original=torch.linalg.solve; records=[]
        def faulty(a,b): return torch.full_like(b,float('nan')) if a.dtype==torch.float32 else original(a,b)
        with patch('torch.linalg.solve',side_effect=faulty):
            result=regmean_merge(self.weights,self.grams,diagnostics=records.append)
        self.assertTrue(torch.isfinite(result).all())
        self.assertIsNone(records[-1]['original_device_fp32_relative_residual'])
        json.dumps(records,allow_nan=False)

    def test_fp32_backend_error_can_fall_back(self):
        original=torch.linalg.solve; records=[]
        def faulty(a,b):
            if a.dtype==torch.float32: raise RuntimeError('synthetic device solve failure')
            return original(a,b)
        with patch('torch.linalg.solve',side_effect=faulty):
            result=regmean_merge(self.weights,self.grams,diagnostics=records.append)
        self.assertTrue(torch.isfinite(result).all())
        self.assertEqual(records[-1]['original_solve_error_type'],'RuntimeError')

    def test_overflowing_fp32_norm_cannot_report_false_zero(self):
        a=torch.eye(2); rhs=torch.full((2,2),1e30); solution=rhs*.99
        self.assertIsNone(device_residual(a,solution,rhs))

    def test_device_residual_backend_error_does_not_veto_verified_cpu_solution(self):
        records=[]
        with patch('smb.numerics.device_residual',side_effect=RuntimeError('synthetic norm backend failure')):
            value=regmean_merge(self.weights,self.grams,diagnostics=records.append)
        a,b=self.equation(); self.assertLess(cpu_residual(a,value.T,b),TOLERANCE)
        self.assertIn('fallback_device_residual_error_diagnostic_only',records[-1])
        self.assertEqual(records[-1]['status'],'PASSED')

    def test_oom_is_not_silently_retried(self):
        oom_cls = getattr(torch, 'OutOfMemoryError', torch.cuda.OutOfMemoryError)
        with patch('torch.linalg.solve',side_effect=oom_cls('synthetic')):
            with self.assertRaises(oom_cls): regmean_merge(self.weights,self.grams)

    def test_reference_failure_not_hidden_by_tolerance_change(self):
        records=[]
        with patch('smb.numerics.device_residual',return_value=.01),patch('smb.numerics.reference_solve',return_value=torch.zeros(12,7,dtype=torch.float64)):
            with self.assertRaisesRegex(ValueError,'unchanged 5e-4'):
                regmean_merge(self.weights,self.grams,diagnostics=records.append)
        self.assertEqual(records[-1]['status'],'FAILED')

    def test_equilibration_does_not_modify_matrix_or_rhs(self):
        a,b=self.equation(); scale=torch.logspace(-8,8,12,dtype=torch.float64)
        a=a*scale[:,None]*scale[None,:]; b=b*scale[:,None]
        before_a,before_b=a.clone(),b.clone()
        solution=reference_solve(a,b)
        self.assertLess(cpu_residual(a,solution,b),1e-12)
        torch.testing.assert_close(a,before_a,rtol=0,atol=0)
        torch.testing.assert_close(b,before_b,rtol=0,atol=0)

    def test_partial_unobserved_coordinate_keeps_mean(self):
        for g in self.grams: g[-1,:]=0; g[:,-1]=0
        result=regmean_merge(self.weights,self.grams,compare_cpu=True)
        torch.testing.assert_close(result[:,-1],(self.weights[0][:,-1]+self.weights[1][:,-1])/2,rtol=0,atol=0)

    def test_negative_gram_diagonal_rejected_with_diagnostics(self):
        self.grams[0][0,0]=-1; records=[]
        with self.assertRaisesRegex(ValueError,'negative Gram'):
            regmean_merge(self.weights,self.grams,diagnostics=records.append)
        self.assertEqual(records[-1]['status'],'FAILED')

    def test_doctor_reference_on_success_preserves_fast_solution(self):
        records=[]; original=regmean_merge(self.weights,self.grams)
        checked=regmean_merge(self.weights,self.grams,diagnostics=records.append,compare_cpu=True)
        torch.testing.assert_close(original,checked,rtol=0,atol=0)
        self.assertIn('condition_2_cpu64',records[-1])
        self.assertLess(records[-1]['cpu64_reference_relative_residual'],5e-4)
        self.assertLess(records[-1]['fp32_cast_solution_cpu64_relative_residual'],5e-4)

    def test_inputs_and_algorithm_settings_unchanged(self):
        before=[x.clone() for x in self.weights+self.grams]
        with patch('smb.numerics.device_residual',return_value=None):
            regmean_merge(self.weights,self.grams)
        for old,new in zip(before,self.weights+self.grams): torch.testing.assert_close(old,new,rtol=0,atol=0)
        self.assertEqual(TOLERANCE,5e-4); self.assertEqual(POLICY['jitter'],0)
        self.assertFalse(POLICY['alpha_changed']); self.assertFalse(POLICY['pseudoinverse'])


if __name__=='__main__': unittest.main()
