"""Parity against the frozen solver used for the main-document checkpoint."""
import ast, contextlib, hashlib, io, unittest
from pathlib import Path
from unittest.mock import patch
import torch
from pmb.optmerge_kernel import merge_matrices, OptMergeSettings, REFERENCE_SNAPSHOT, REFERENCE_SHA256
from pmb.engine import compute

class SnapshotParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data=Path(REFERENCE_SNAPSHOT).read_bytes()
        assert hashlib.sha256(data).hexdigest()==REFERENCE_SHA256
        fn=next(n for n in ast.parse(data).body if isinstance(n,ast.FunctionDef) and n.name=="merge_one_matrix")
        class CPU(ast.NodeTransformer):
            def visit_Call(self,node):
                node=self.generic_visit(node)
                if isinstance(node.func,ast.Attribute) and node.func.attr=="cuda": return node.func.value
                return node
        module=ast.fix_missing_locations(CPU().visit(ast.Module(body=[fn],type_ignores=[])))
        ns={"torch":torch}; exec(compile(module,REFERENCE_SNAPSHOT,"exec"),ns)
        cls.reference=staticmethod(ns["merge_one_matrix"])

    def ref(self,values):
        with patch("torch.cuda.current_device",return_value=0),patch("torch.cuda.empty_cache"),contextlib.redirect_stdout(io.StringIO()):
            return self.reference("test",values,iter_num=300)

    def test_snapshot_parity(self):
        for n,shape,zeros in [(2,(8,6),False),(4,(9,7),False),(5,(8,6),False),(4,(8,6),True),(4,(2,2),False)]:
            with self.subTest(n=n,shape=shape,zeros=zeros):
                torch.manual_seed(27)
                values=(torch.randn(n,*shape)*.1).bfloat16()
                if zeros: values.zero_()
                else: values[0].zero_()
                actual,meta=merge_matrices(list(values),OptMergeSettings())
                torch.testing.assert_close(actual,self.ref(values),rtol=0,atol=0)
                self.assertEqual(meta["variant"],"grounding1e6_20261031_sgd_bf16")

    def test_engine_bf16_arithmetic(self):
        class Reader:
            def __init__(self,v): self.value=v; self.specs={"weight":{}}
            def get(self,key): return self.value
        torch.manual_seed(73)
        base=torch.randn(8,6)
        experts=[base+torch.randn_like(base)*.1 for _ in range(4)]
        values=torch.stack([x.bfloat16()-base.bfloat16() for x in experts])
        state={"method":"optmerge","config":{"settings":{"final_scale":1.},"experts":[{"id":str(i)} for i in range(4)]}}
        row={"key":"weight","action":"matrix","family":"language"}
        actual,_=compute(row,[Reader(base)]+[Reader(x) for x in experts],state,"cpu")
        torch.testing.assert_close(actual,base.bfloat16()+self.ref(values),rtol=0,atol=0)

    def test_nonfinite_rejected(self):
        x=torch.ones(4,4); x[0,0]=float("nan")
        with self.assertRaises(ValueError): merge_matrices([x,torch.ones(4,4)],OptMergeSettings())
