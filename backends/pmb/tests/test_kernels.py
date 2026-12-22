import unittest
import torch
from pmb.kernels import svc, csp, poe, poe_block, merge_matrix


class Kernels(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42); torch.set_num_threads(1)

    def test_svc_duplicate_experts_returns_one(self):
        a = torch.randn(9,13)
        result, _ = svc([a,a], 2*a, .5, 3)
        torch.testing.assert_close(result, a, atol=3e-6, rtol=3e-6)

    def test_svc_zero_carrier(self):
        a = torch.randn(5,3)
        result, meta = svc([a,-a], a-a, .5)
        self.assertEqual(torch.count_nonzero(result), 0)
        self.assertTrue(meta['zero_carrier'])

    def test_svc_tiles_equal(self):
        ds = [torch.randn(7,9) for _ in range(2)]
        x, _ = svc(ds, sum(ds), .5, 1)
        y, _ = svc(ds, sum(ds), .5, 128)
        torch.testing.assert_close(x,y,rtol=2e-6,atol=2e-6)

    def test_svc_alpha_one_only_suppresses(self):
        ds = [torch.randn(4,7) for _ in range(2)]
        _, meta = svc(ds,sum(ds),1)
        self.assertLessEqual(meta['gamma_max'],1)

    def test_svc_zero_expert_is_finite(self):
        a = torch.randn(5,8)
        value, _ = svc([a,torch.zeros_like(a)], a, .5)
        self.assertTrue(torch.isfinite(value).all())

    def test_svc_nonfinite_rejected(self):
        a = torch.ones(2,3); a[0,0] = float('nan')
        with self.assertRaises(ValueError): svc([a,a], a, .5)

    def test_svc_shape_rejected(self):
        with self.assertRaises(ValueError): svc([torch.ones(2,3)], torch.ones(3,2), .5)

    def test_csp_orthogonality_and_idempotence(self):
        b, d = torch.randn(7,9), torch.randn(7,9)
        x, meta = csp(b,d,2); y,_ = csp(b,x,2)
        self.assertLess(meta['left_leak_relative'], 1e-6)
        self.assertLess(meta['right_leak_relative'], 1e-6)
        torch.testing.assert_close(x,y,atol=2e-6,rtol=2e-6)

    def test_csp_full_rank_zero(self):
        for shape in ((3,5),(5,3)):
            x,_ = csp(torch.randn(shape),torch.randn(shape),20)
            self.assertLess(x.abs().max(),3e-6)

    def test_csp_zero_base_identity(self):
        d = torch.randn(4,7)
        x,meta = csp(torch.zeros_like(d),d,1)
        torch.testing.assert_close(x,d,rtol=0,atol=0)
        self.assertTrue(meta['zero_base_identity_extension'])

    def test_poe_all_zero(self):
        x,meta = poe([torch.zeros(7,5)]*2,3,5,.01,.1)
        self.assertEqual(torch.count_nonzero(x),0)
        self.assertEqual(meta['all_rows_processed'],7)
        self.assertEqual(meta['blocks'][-1]['row_end'],7)

    def test_poe_rectangular_remainder(self):
        for shape in ((7,4),(3,8)):
            ds=[torch.randn(shape) for _ in range(2)]
            x,meta=poe(ds,3,3,.1,.1)
            pieces=[poe_block([d[i:i+3] for d in ds],3,.1,.1)[0] for i in range(0,shape[0],3)]
            torch.testing.assert_close(x,torch.cat(pieces))
            self.assertEqual(x.shape,ds[0].shape)
            self.assertEqual(meta['all_rows_processed'],shape[0])

    def test_poe_zero_expert_omitted_explicitly(self):
        a = torch.randn(3,8)
        x,meta=poe_block([a,torch.zeros_like(a)],3,.1,.1)
        y,_=poe_block([a],3,.1,.1)
        torch.testing.assert_close(x,y)
        self.assertEqual(meta['zero_experts_omitted'],1)

    def test_poe_default_settings_small_and_duplicate_updates(self):
        for scale in (1.,.01,.0001):
            a=torch.randn(5,11)*scale
            for b in (a.clone(),torch.randn_like(a)*scale):
                value,_=poe([a,b],256,50,.001,.00001)
                self.assertTrue(torch.isfinite(value).all())

    def test_invalid_settings_rejected(self):
        a=torch.ones(3,4)
        for call in (lambda: svc([a],a,0),lambda: csp(a,a,0),lambda:poe([a],0,3,.1,.1),
                     lambda:poe_block([a],0,.1,.1),lambda:poe_block([a],2,0,.1)):
            with self.assertRaises(ValueError): call()

    def test_fp64_requires_explicit_conversion(self):
        a = torch.randn(2,3,dtype=torch.float64)
        with self.assertRaises(ValueError): svc([a],a,.5)

    def test_rank_deficient_svc(self):
        a=torch.randn(8,1)@torch.randn(1,5)
        x,_=svc([a,a],2*a,.5)
        torch.testing.assert_close(x,a,atol=3e-6,rtol=3e-6)


if __name__ == '__main__': unittest.main()
