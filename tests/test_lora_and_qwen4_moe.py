"""Comprehensive tests for Virtual LoRA Checkpoint, Zero-Dilution Hybrid Merging, and Qwen4-MoE 3D Fused Experts."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "backends/pmb", ROOT / "backends/smb"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from core import baseline, parameter_scope as scope
from core.checkpoint_audit.checkpoints import Checkpoint, load_inputs, reader_touches_key
from core.checkpoint_audit.lora import LoRACheckpoint, is_lora_checkpoint_dir
from pmb import engine as pmb_engine
from smb import adapter as smb_adapter, cads_flow as cf, engine as smb_engine


def _qwen4_base_config():
    return {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "tie_word_embeddings": False,
        "text_config": {
            "model_type": "qwen4_moe_text",
            "num_hidden_layers": 2,
            "hidden_size": 8,
            "moe_intermediate_size": 6,
            "shared_expert_intermediate_size": 6,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "max_position_embeddings": 128,
            "vocab_size": 16,
            "layer_types": ["linear_attention", "full_attention"],
        },
        "vision_config": {
            "model_type": "qwen4_moe_vision",
            "depth": 1,
            "hidden_size": 4,
            "out_hidden_size": 8,
        },
    }


def _make_qwen4_base_tensors(seed: int = 101) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)

    def r(*shape):
        return (torch.randn(shape, generator=g) * 0.2).to(torch.bfloat16)

    return {
        "model.language_model.embed_tokens.weight": r(16, 8),
        "lm_head.weight": r(16, 8),
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": r(12, 8),
        "model.language_model.layers.0.mlp.gate.weight": r(4, 8),
        "model.language_model.layers.0.mlp.shared_expert_gate.weight": r(1, 8),
        "model.language_model.layers.0.mlp.shared_expert.down_proj.weight": r(8, 6),
        "model.language_model.layers.0.mlp.experts.gate_up_proj": r(4, 12, 8),
        "model.language_model.layers.0.mlp.experts.down_proj": r(4, 8, 6),
        "model.language_model.layers.0.ple.ple_embedding.ngram_heads_offsets": torch.tensor([0, 4], dtype=torch.int64),
        "model.language_model.layers.1.self_attn.q_proj.weight": r(8, 8),
        "model.language_model.layers.1.mlp.gate.weight": r(4, 8),
        "model.language_model.layers.1.mlp.experts.gate_up_proj": r(4, 12, 8),
        "model.language_model.layers.1.mlp.experts.down_proj": r(4, 8, 6),
        "model.visual.blocks.0.attn.qkv.weight": r(12, 4),
        "model.visual.merger.linear_fc1.weight": r(8, 4),
        "mtp.fc_hidden.weight": r(8, 8),
    }


def _write_full_ckpt(directory: Path, tensors: dict[str, torch.Tensor], cfg: dict | None = None):
    directory.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(directory / "model.safetensors"))
    (directory / "config.json").write_text(json.dumps(cfg or _qwen4_base_config(), indent=2), encoding="utf-8")


def _write_lora_ckpt(directory: Path, adapter_cfg: dict, tensors: dict[str, torch.Tensor], subdir: str | None = None):
    target = directory / subdir if subdir else directory
    target.mkdir(parents=True, exist_ok=True)
    (target / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2), encoding="utf-8")
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(target / "adapter_model.safetensors"))


class TestVirtualLoRACheckpoint(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        self.base_tensors = _make_qwen4_base_tensors(11)
        self.base_dir = self.root / "base"
        _write_full_ckpt(self.base_dir, self.base_tensors)
        self.base = Checkpoint(self.base_dir)

    def tearDown(self):
        self._tmp.cleanup()

    def test_2d_lora_rslora_fan_in_fan_out_patterns_and_modules_to_save(self):
        torch.manual_seed(3)
        # 1) Standard LoRA + stripped prefix (`model.layers.0...` without `language_model.`) + rank_pattern/alpha_pattern
        a_qkv = torch.randn(2, 8)
        b_qkv = torch.randn(12, 2)
        a_q = torch.randn(4, 8)
        b_q = torch.randn(8, 4)
        saved_down = torch.randn(8, 6, dtype=torch.bfloat16)
        adp_dir = self.root / "lora_std"
        _write_lora_ckpt(
            adp_dir,
            {
                "peft_type": "LORA",
                "r": 2,
                "lora_alpha": 6,
                "use_rslora": False,
                "fan_in_fan_out": False,
                "rank_pattern": {"self_attn.q_proj": 4},
                "alpha_pattern": {"self_attn.q_proj": 12},
                "modules_to_save": ["shared_expert.down_proj"],
            },
            {
                "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.weight": a_qkv,
                "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_B.weight": b_qkv,
                "base_model.model.model.language_model.layers.1.self_attn.q_proj.lora_A.default.weight": a_q,
                "base_model.model.model.language_model.layers.1.self_attn.q_proj.lora_B.default.weight": b_q,
                "base_model.model.model.language_model.layers.0.mlp.shared_expert.down_proj.modules_to_save.default.weight": saved_down,
            },
        )
        self.assertTrue(is_lora_checkpoint_dir(adp_dir))
        reader = LoRACheckpoint(adp_dir, self.base)
        k_qkv = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
        k_q = "model.language_model.layers.1.self_attn.q_proj.weight"
        k_down = "model.language_model.layers.0.mlp.shared_expert.down_proj.weight"
        self.assertEqual(reader.touched_keys, frozenset({k_qkv, k_q, k_down}))
        self.assertTrue(reader_touches_key(reader, k_qkv))
        self.assertFalse(reader_touches_key(reader, "lm_head.weight"))

        # Exact mathematical parity
        exp_qkv = (self.base_tensors[k_qkv].float() + (6.0 / 2.0) * (b_qkv @ a_qkv)).to(torch.bfloat16)
        exp_q = (self.base_tensors[k_q].float() + (12.0 / 4.0) * (b_q @ a_q)).to(torch.bfloat16)
        torch.testing.assert_close(reader.get(k_qkv), exp_qkv, rtol=0, atol=0)
        torch.testing.assert_close(reader.get(k_q), exp_q, rtol=0, atol=0)
        torch.testing.assert_close(reader.get(k_down), saved_down, rtol=0, atol=0)
        torch.testing.assert_close(reader.get("lm_head.weight"), self.base_tensors["lm_head.weight"], rtol=0, atol=0)

        # 2) rsLoRA + fan_in_fan_out=True
        a_fifo = torch.randn(4, 12)  # [r, out] since transposed
        b_fifo = torch.randn(8, 4)   # [in, r]
        adp_rs = self.root / "lora_rslora"
        _write_lora_ckpt(
            adp_rs,
            {"peft_type": "LORA", "r": 4, "lora_alpha": 8, "use_rslora": True, "fan_in_fan_out": True},
            {
                "base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv.lora_A.weight": a_fifo,
                "base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv.lora_B.weight": b_fifo,
            },
        )
        rs_reader = LoRACheckpoint(adp_rs, self.base)
        exp_delta = ((b_fifo @ a_fifo) * (8.0 / math.sqrt(4))).T
        torch.testing.assert_close(rs_reader.get_delta(k_qkv), exp_delta, rtol=1e-5, atol=1e-5)

    def test_peft_subfolder_lpfchan_and_dual_full_plus_adapter_rumiii(self):
        torch.manual_seed(5)
        # 1) LPFchan layout: peft/adapter_config.json + peft/adapter_model.safetensors targeting lm_head
        a_lm = torch.randn(3, 8)
        b_lm = torch.randn(16, 3)
        lpf_dir = self.root / "lpfchan"
        _write_lora_ckpt(
            lpf_dir,
            {"peft_type": "LORA", "r": 3, "lora_alpha": 3, "target_modules": ["lm_head"]},
            {
                "base_model.model.lm_head.lora_A.weight": a_lm,
                "base_model.model.lm_head.lora_B.weight": b_lm,
            },
            subdir="peft",
        )
        self.assertTrue(is_lora_checkpoint_dir(lpf_dir))
        lpf = LoRACheckpoint(lpf_dir, self.base)
        self.assertEqual(lpf.touched_keys, frozenset({"lm_head.weight"}))
        self.assertEqual(set(lpf.weight_map.values()), {"peft/adapter_model.safetensors"})
        exp_lm = (self.base_tensors["lm_head.weight"].float() + (b_lm @ a_lm)).to(torch.bfloat16)
        torch.testing.assert_close(lpf.get("lm_head.weight"), exp_lm, rtol=0, atol=0)
        ident = lpf.identity(hash_weights=True)
        self.assertTrue(ident["is_lora"])
        self.assertIn("peft/adapter_model.safetensors", ident["weight_sha256"])

        # 2) Rumiii dual full+adapter layout: full weights + config.json + adapter_config.json opens as full Checkpoint
        dual_dir = self.root / "rumiii_dual"
        modified = {k: (v + 0.1 if v.is_floating_point() else v) for k, v in self.base_tensors.items()}
        _write_full_ckpt(dual_dir, modified)
        _write_lora_ckpt(
            dual_dir,
            {"peft_type": "LORA", "r": 2, "lora_alpha": 4},
            {"base_model.model.lm_head.lora_A.weight": torch.randn(2, 8), "base_model.model.lm_head.lora_B.weight": torch.randn(16, 2)},
        )
        self.assertFalse(is_lora_checkpoint_dir(dual_dir))
        dual_ckpt = Checkpoint(dual_dir)
        self.assertFalse(dual_ckpt.is_lora)
        torch.testing.assert_close(dual_ckpt.get("lm_head.weight"), modified["lm_head.weight"], rtol=0, atol=0)

    def test_3d_fused_moe_param_wrapper_rico03_layout(self):
        torch.manual_seed(9)
        E, r = 4, 2
        # gate_up_proj: [4, 12, 8], down_proj: [4, 8, 6]
        a_gu = torch.randn(E * r, 8)
        b_gu = torch.randn(12, E * r)
        a_dn = torch.randn(E * r, 6)
        b_dn = torch.randn(8, E * r)
        moe_dir = self.root / "rico03_moe"
        _write_lora_ckpt(
            moe_dir,
            {
                "peft_type": "LORA",
                "r": r,
                "lora_alpha": 4,
                "target_parameters": ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
            },
            {
                "base_model.model.model.language_model.layers.0.mlp.experts.base_layer.lora_A.weight": a_gu,
                "base_model.model.model.language_model.layers.0.mlp.experts.base_layer.lora_B.weight": b_gu,
                "base_model.model.model.language_model.layers.0.mlp.experts.lora_A.weight": a_dn,
                "base_model.model.model.language_model.layers.0.mlp.experts.lora_B.weight": b_dn,
            },
        )
        reader = LoRACheckpoint(moe_dir, self.base)
        k_gu = "model.language_model.layers.0.mlp.experts.gate_up_proj"
        k_dn = "model.language_model.layers.0.mlp.experts.down_proj"
        self.assertEqual(reader.touched_keys, frozenset({k_gu, k_dn}))
        scale = 4.0 / r
        full_gu = reader.get(k_gu)
        full_dn = reader.get(k_dn)
        for e in range(E):
            exp_d_gu = (b_gu[:, e * r:(e + 1) * r] @ a_gu[e * r:(e + 1) * r, :]) * scale
            exp_d_dn = (b_dn[:, e * r:(e + 1) * r] @ a_dn[e * r:(e + 1) * r, :]) * scale
            torch.testing.assert_close(reader.get_delta_slice(k_gu, e), exp_d_gu, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(reader.get_delta_slice(k_dn, e), exp_d_dn, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(full_gu[e], (self.base_tensors[k_gu][e].float() + exp_d_gu).to(torch.bfloat16), rtol=0, atol=0)
            torch.testing.assert_close(full_dn[e], (self.base_tensors[k_dn][e].float() + exp_d_dn).to(torch.bfloat16), rtol=0, atol=0)

    def test_fail_closed_guards(self):
        # 1) Unsupported peft_type
        d1 = self.root / "bad_type"
        _write_lora_ckpt(d1, {"peft_type": "PREFIX_TUNING", "r": 2, "lora_alpha": 4}, {"x": torch.zeros(2, 2)})
        with self.assertRaises(ValueError):
            LoRACheckpoint(d1, self.base)

        # 2) use_dora=True rejected
        d2 = self.root / "bad_dora"
        _write_lora_ckpt(d2, {"peft_type": "LORA", "r": 2, "lora_alpha": 4, "use_dora": True}, {"base_model.model.lm_head.lora_A.weight": torch.zeros(2, 8), "base_model.model.lm_head.lora_B.weight": torch.zeros(16, 2)})
        with self.assertRaises(ValueError):
            LoRACheckpoint(d2, self.base)

        # 3) Orphaned lora_A without lora_B
        d3 = self.root / "bad_orphan"
        _write_lora_ckpt(d3, {"peft_type": "LORA", "r": 2, "lora_alpha": 4}, {"base_model.model.lm_head.lora_A.weight": torch.zeros(2, 8)})
        with self.assertRaises(ValueError):
            LoRACheckpoint(d3, self.base)

        # 4) Unmapped key / shape mismatch
        d4 = self.root / "bad_shape"
        _write_lora_ckpt(
            d4,
            {"peft_type": "LORA", "r": 2, "lora_alpha": 4},
            {"base_model.model.lm_head.lora_A.weight": torch.zeros(2, 7), "base_model.model.lm_head.lora_B.weight": torch.zeros(16, 2)},
        )
        with self.assertRaises(ValueError):
            LoRACheckpoint(d4, self.base)


class TestHybridPMBAndQwen4MoESMB(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        self.old_scope = os.environ.get("MERGE_PARAMETER_SCOPE_JSON")

    def tearDown(self):
        if self.old_scope is None:
            os.environ.pop("MERGE_PARAMETER_SCOPE_JSON", None)
        else:
            os.environ["MERGE_PARAMETER_SCOPE_JSON"] = self.old_scope
        self._tmp.cleanup()

    def test_pmb_hybrid_full_plus_lora_3d_moe_slicing_and_zero_dilution(self):
        torch.manual_seed(21)
        base_t = _make_qwen4_base_tensors(21)
        base_dir = self.root / "base"
        _write_full_ckpt(base_dir, base_t)

        # 2 Full experts (modify all floating tensors, including router & 3D MoE experts & lm_head)
        f1_t = {k: (v.float() + 0.10).to(v.dtype) if v.is_floating_point() else v.clone() for k, v in base_t.items()}
        f2_t = {k: (v.float() + 0.30).to(v.dtype) if v.is_floating_point() else v.clone() for k, v in base_t.items()}
        # Keep slice 3 of layers.0.mlp.experts.down_proj untouched on both full experts to verify exact skip
        k_dn0 = "model.language_model.layers.0.mlp.experts.down_proj"
        f1_t[k_dn0][3].copy_(base_t[k_dn0][3])
        f2_t[k_dn0][3].copy_(base_t[k_dn0][3])
        f1_dir, f2_dir = self.root / "full1", self.root / "full2"
        _write_full_ckpt(f1_dir, f1_t)
        _write_full_ckpt(f2_dir, f2_t)

        # 2 Attention-only LoRA experts (do NOT touch 3D MoE experts or lm_head!)
        l1_dir, l2_dir = self.root / "lora_attn1", self.root / "lora_attn2"
        _write_lora_ckpt(
            l1_dir,
            {"peft_type": "LORA", "r": 2, "lora_alpha": 2},
            {
                "base_model.model.model.language_model.layers.1.self_attn.q_proj.lora_A.weight": torch.ones(2, 8) * 0.25,
                "base_model.model.model.language_model.layers.1.self_attn.q_proj.lora_B.weight": torch.ones(8, 2) * 0.25,
            },
        )
        _write_lora_ckpt(
            l2_dir,
            {"peft_type": "LORA", "r": 2, "lora_alpha": 2},
            {
                "base_model.model.model.layers.1.self_attn.q_proj.lora_A.weight": torch.ones(2, 8) * 0.5,
                "base_model.model.model.layers.1.self_attn.q_proj.lora_B.weight": torch.ones(8, 2) * 0.5,
            },
        )

        # 1 lm_head-only LoRA (LPFchan style in peft/ subfolder)
        l3_dir = self.root / "lora_lmhead"
        a_lm = torch.ones(2, 8) * 0.5
        b_lm = torch.ones(16, 2) * 0.5
        _write_lora_ckpt(
            l3_dir,
            {"peft_type": "LORA", "r": 2, "lora_alpha": 2, "target_modules": ["lm_head"]},
            {"base_model.model.lm_head.lora_A.weight": a_lm, "base_model.model.lm_head.lora_B.weight": b_lm},
            subdir="peft",
        )

        pol = scope.preset("qwen4-moe", "mean")
        cfg = {
            "schema_version": 1,
            "base_path": str(base_dir),
            "experts": [
                {"id": "full1", "role": "full1", "path": str(f1_dir)},
                {"id": "full2", "role": "full2", "path": str(f2_dir)},
                {"id": "attn1", "role": "attn1", "path": str(l1_dir)},
                {"id": "attn2", "role": "attn2", "path": str(l2_dir)},
                {"id": "lpf", "role": "lpf", "path": str(l3_dir)},
            ],
            "compatibility": None,
            "scope": "e0_full_vlm_matched",
            "base_provenance": "unit test hybrid full+lora",
            "export_name": "merged-qwen4",
            "parameter_scope_policy": pol,
            "settings": {
                "dtype": "bfloat16",
                "final_scale": 1.0,
                "carrier_scale": 1.0,
                "nonmatrix_rule": "mean_delta",
                "svc": {"alpha": 0.2, "rank_tile": 4},
                "csp": {"rank": 2},
                "poe": {"block_rows": 4, "steps": 5, "jitter": 1e-4, "tol": 1e-4},
            },
        }
        cfg_path = self.root / "pmb_hybrid.json"
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        run_root = self.root / "run_hybrid" / "state"
        pmb_engine.prepare(cfg_path, "mean", run_root)
        pmb_engine.doctor(run_root, "cpu")
        report = pmb_engine.merge(run_root, ["cpu"], subprocesses=False)
        self.assertEqual(report["status"], "CHECKSUMS_VERIFIED_NOT_BUSINESS_EVALUATED")

        out_ckpt = Checkpoint(self.root / "run_hybrid" / "merged-qwen4")
        # 1) Router is protected -> bit-for-bit identical to Base
        k_gate = "model.language_model.layers.0.mlp.gate.weight"
        torch.testing.assert_close(out_ckpt.get(k_gate), base_t[k_gate], rtol=0, atol=0)
        # 2) 3D MoE experts: ZERO dilution from the 3 untouched LoRAs! Must equal mean of ONLY full1 (+0.1) & full2 (+0.3) -> +0.2!
        k_gu0 = "model.language_model.layers.0.mlp.experts.gate_up_proj"
        expected_gu0 = (base_t[k_gu0].float() + 0.5 * ((f1_t[k_gu0].float() - base_t[k_gu0].float()) + (f2_t[k_gu0].float() - base_t[k_gu0].float()))).to(torch.bfloat16)
        torch.testing.assert_close(out_ckpt.get(k_gu0), expected_gu0, rtol=0, atol=0)
        # Untouched slice 3 of down_proj stays bit-for-bit Base
        torch.testing.assert_close(out_ckpt.get(k_dn0)[3], base_t[k_dn0][3], rtol=0, atol=0)
        # 3) lm_head: expert_mean over ONLY the 3 touching experts (full1, full2, lpf), NOT diluted by attn1/attn2!
        lpf_lm = (base_t["lm_head.weight"].float() + (b_lm @ a_lm)).to(torch.bfloat16)
        expected_lm = ((f1_t["lm_head.weight"].float() + f2_t["lm_head.weight"].float() + lpf_lm.float()) / 3.0).to(torch.bfloat16)
        torch.testing.assert_close(out_ckpt.get("lm_head.weight"), expected_lm, rtol=0, atol=0)

        # 4) Pure LoRA-only case where ONLY lpf touches lm_head -> 100% preserved (no 1/K shrinkage!)
        cfg_lora_only = dict(cfg, experts=[
            {"id": "attn1", "role": "attn1", "path": str(l1_dir)},
            {"id": "lpf", "role": "lpf", "path": str(l3_dir)},
        ], export_name="merged-lora-only")
        cfg_lo_path = self.root / "pmb_lora_only.json"
        cfg_lo_path.write_text(json.dumps(cfg_lora_only, indent=2), encoding="utf-8")
        run_lo = self.root / "run_lo" / "state"
        pmb_engine.prepare(cfg_lo_path, "mean", run_lo)
        pmb_engine.doctor(run_lo, "cpu")
        pmb_engine.merge(run_lo, ["cpu"], subprocesses=False)
        out_lo = Checkpoint(self.root / "run_lo" / "merged-lora-only")
        torch.testing.assert_close(out_lo.get("lm_head.weight"), lpf_lm, rtol=0, atol=0)
        # Untouched 3D MoE experts stay bit-for-bit Base
        torch.testing.assert_close(out_lo.get(k_gu0), base_t[k_gu0], rtol=0, atol=0)

    def test_calibflow_participating_zero_dilution_and_3d_moe_solver(self):
        eye = torch.eye(4)
        zero = torch.zeros(4, 4)
        cfg = dict(mode="calibflow", lambda_gen=1.0, general_data="general.jsonl", reweight_mode="none")
        # Single active expert vs [active, non-participating LoRA with valid Gram]: MUST match bit-for-bit!
        w_single, d_single = cf.solve_cads_flow_layer(zero, [eye], [eye], cfg, general_gram=eye)
        w_part, d_part = cf.solve_cads_flow_layer(zero, [eye, zero], [eye, eye], cfg, general_gram=eye, participating=[True, False])
        torch.testing.assert_close(w_part, w_single, rtol=0, atol=0)
        self.assertEqual(d_part["participating"], [True, False])
        self.assertEqual(d_part["k_eff"], 1)

        # Contrast: without participating=False, a full-model zero-delta with valid Gram DOES anchor to Base
        w_full_zero, _ = cf.solve_cads_flow_layer(zero, [eye, zero], [eye, eye], cfg, general_gram=eye)
        self.assertLess(float(w_full_zero.float().norm()), float(w_part.float().norm()))

        # All non-participating -> exact Base copy
        w_none, d_none = cf.solve_cads_flow_layer(eye, [2 * eye, 3 * eye], [eye, eye], cfg, participating=[False, False])
        torch.testing.assert_close(w_none, eye.bfloat16(), rtol=0, atol=0)
        self.assertTrue(d_none["zero_delta"])

        # 3D fused MoE solver: E=4 slices, slice 2 untouched, slice 1 has None Gram (zero-token routed fallback)
        torch.manual_seed(44)
        base3 = torch.randn(4, 6, 4, dtype=torch.bfloat16)
        exp1 = base3.clone(); exp2 = base3.clone()
        exp1[0] = (base3[0].float() + 0.2).to(torch.bfloat16)
        exp2[0] = (base3[0].float() + 0.4).to(torch.bfloat16)
        exp1[1] = (base3[1].float() - 0.3).to(torch.bfloat16)
        exp2[1] = (base3[1].float() + 0.1).to(torch.bfloat16)
        # slice 2 untouched on all experts; slice 3 touched only by exp1
        exp1[3] = (base3[3].float() + 0.5).to(torch.bfloat16)
        grams1 = [eye, None, eye, eye]
        grams2 = [eye, None, eye, eye]
        merged3, diag3 = cf.solve_cads_flow_layer_3d(
            base3, [exp1, exp2, base3], [grams1, grams2, [eye] * 4],
            cfg, method="calibflow", participating=[True, True, False], key="layers.0.mlp.experts.gate_up_proj"
        )
        self.assertEqual(list(merged3.shape), [4, 6, 4])
        self.assertEqual(merged3.dtype, torch.bfloat16)
        self.assertEqual(diag3["slices_total"], 4)
        self.assertEqual(diag3["slices_modified"], 3)
        self.assertEqual(diag3["slices_zero_delta"], 1)
        torch.testing.assert_close(merged3[2], base3[2], rtol=0, atol=0)
        self.assertTrue(torch.isfinite(merged3.float()).all())

    def test_smb_collect_and_combine_on_synthetic_qwen4_moe_block(self):
        torch.manual_seed(77)

        class TinyExperts(nn.Module):
            def __init__(self, E=4, h=8, ffn=6):
                super().__init__()
                self.gate_up_proj = nn.Parameter(torch.randn(E, 2 * ffn, h) * 0.2)
                self.down_proj = nn.Parameter(torch.randn(E, h, ffn) * 0.2)

            def forward(self, hidden_states, top_k_index, top_k_weights):
                B, S, H = hidden_states.shape
                flat_x = hidden_states.reshape(-1, H)
                flat_idx = top_k_index.reshape(-1, top_k_index.shape[-1])
                flat_w = top_k_weights.reshape(-1, top_k_weights.shape[-1])
                out = torch.zeros_like(flat_x)
                for e in range(self.gate_up_proj.shape[0]):
                    for k in range(flat_idx.shape[1]):
                        mask = flat_idx[:, k] == e
                        if mask.any():
                            xe = flat_x[mask]
                            gu = F.linear(xe, self.gate_up_proj[e])
                            g, u = gu.chunk(2, dim=-1)
                            ye = F.linear(F.silu(g) * u, self.down_proj[e])
                            out[mask] += ye * flat_w[mask, k:k + 1]
                return out.reshape(B, S, H)

        class TinyLayer(nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = nn.Module()
                self.self_attn.q_proj = nn.Linear(8, 8, bias=False)
                self.mlp = nn.Module()
                self.mlp.gate = nn.Linear(8, 4, bias=False)
                self.mlp.experts = TinyExperts(4, 8, 6)

            def forward(self, h, **kw):
                q = self.self_attn.q_proj(h)
                # Deterministically route only to experts 0, 1, 2 (leaving expert 3 with 0 tokens!)
                idx = torch.tensor([[[0, 1], [1, 2], [2, 0]]], dtype=torch.long)
                w = torch.full((1, 3, 2), 0.5, dtype=h.dtype)
                return q + self.mlp.experts(h, idx, w)

        class TinyVLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = nn.Module()
                self.model.language_model = nn.Module()
                self.model.language_model.layers = nn.ModuleList([TinyLayer()])

        model = TinyVLM().to(torch.bfloat16).eval()
        sd = {k: v.detach().contiguous() for k, v in model.state_dict().items()}
        base_dir = self.root / "syn_base"
        _write_full_ckpt(base_dir, sd)
        # Full expert 1 modifies everything; LoRA expert 2 modifies only q_proj + 3D MoE experts
        sd1 = {k: (v.float() + 0.05).to(v.dtype) for k, v in sd.items()}
        e1_dir = self.root / "syn_e1"
        _write_full_ckpt(e1_dir, sd1)

        e2_dir = self.root / "syn_e2_lora"
        _write_lora_ckpt(
            e2_dir,
            {"peft_type": "LORA", "r": 2, "lora_alpha": 4, "target_parameters": ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]},
            {
                "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(2, 8) * 0.1,
                "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(8, 2) * 0.1,
                "base_model.model.model.language_model.layers.0.mlp.experts.base_layer.lora_A.weight": torch.randn(8, 8) * 0.1,
                "base_model.model.model.language_model.layers.0.mlp.experts.base_layer.lora_B.weight": torch.randn(12, 8) * 0.1,
                "base_model.model.model.language_model.layers.0.mlp.experts.lora_A.weight": torch.randn(8, 6) * 0.1,
                "base_model.model.model.language_model.layers.0.mlp.experts.lora_B.weight": torch.randn(8, 8) * 0.1,
            },
        )

        readers = load_inputs({
            "schema_version": 1,
            "base_path": str(base_dir),
            "experts": [
                {"id": "e1", "role": "e1", "path": str(e1_dir)},
                {"id": "e2", "role": "e2", "path": str(e2_dir)},
            ],
        })
        block = {
            "id": "000",
            "name": "model.language_model.layers.0",
            "family": "language",
            "linear_keys": [
                "model.language_model.layers.0.self_attn.q_proj.weight",
                "model.language_model.layers.0.mlp.experts.gate_up_proj",
                "model.language_model.layers.0.mlp.experts.down_proj",
            ],
        }
        rows = [{"id": "s0", "role": "e1", "images": []}]
        cached = {"s0": {"h": torch.randn(1, 3, 8, dtype=torch.bfloat16), "kw": {}}}
        settings = {"cads_flow": cf.default_settings("calibflow"), "regmean_alpha": 0.1}
        s1, _ = smb_engine.collect(model, block, cached, rows, readers[1], readers[0], "calibflow", 2, settings=settings, anchor=readers[0])
        s2, _ = smb_engine.collect(model, block, cached, rows, readers[2], readers[0], "calibflow", 2, settings=settings, anchor=readers[0])

        k_gu = "model.language_model.layers.0.mlp.experts.gate_up_proj"
        k_dn = "model.language_model.layers.0.mlp.experts.down_proj"
        # Routed experts 0,1,2 have Grams; expert 3 (0 routed tokens) cleanly has None without crashing!
        self.assertEqual(s1[k_gu]["active_routed_slices"], 3)
        self.assertIsNotNone(s1[k_gu]["grams_per_slice"][0])
        self.assertIsNone(s1[k_gu]["grams_per_slice"][3])
        self.assertIsNotNone(s1[k_dn]["grams_per_slice"][0])
        self.assertEqual(list(s1[k_dn]["grams_per_slice"][0].shape), [6, 6])

        merged_vals, merged_meta = smb_engine.combine(block, [s1, s2], readers, "calibflow", settings, torch.device("cpu"))
        self.assertEqual(list(merged_vals[k_gu].shape), [4, 12, 8])
        self.assertEqual(list(merged_vals[k_dn].shape), [4, 8, 6])
        self.assertTrue(torch.isfinite(merged_vals[k_gu].float()).all())
        self.assertTrue(torch.isfinite(merged_vals[k_dn].float()).all())
        self.assertEqual(merged_meta[k_gu]["cads_flow"]["slices_total"], 4)

    def test_qwen4_moe_configs_and_manifests_and_baseline_resolved_config(self):
        q4_dir = ROOT / "configs/qwen4-moe"
        self.assertTrue(q4_dir.is_dir())
        for method in baseline.METHODS:
            pol = scope.preset("qwen4-moe", method)
            self.assertEqual(pol["baseline"], method)
            self.assertTrue(pol.get("slice_3d_regex"))
            scope.activate(pol)
            self.assertFalse(scope.selected("model.language_model.layers.0.mlp.gate.weight", {"dtype": "BF16", "shape": [256, 2048]}))
            self.assertTrue(scope.is_sliced_3d("model.language_model.layers.0.mlp.experts.gate_up_proj", {"dtype": "BF16", "shape": [256, 1024, 2048]}, pol))
            self.assertTrue(scope.is_sliced_3d("model.language_model.layers.0.mlp.experts.down_proj", {"dtype": "BF16", "shape": [256, 2048, 512]}, pol))

        for fname, expected_n in (
            ("experts_phase1_lora6.json", 6),
            ("experts_phase2_hybrid10.json", 10),
            ("experts_general10.json", 10),
            ("experts_domainmix16.json", 16),
        ):
            data = json.loads((q4_dir / fname).read_text(encoding="utf-8"))
            self.assertEqual(data["base"], "Qwen/Qwen4-35B-A3B")
            self.assertEqual(len(data["experts"]), expected_n)
            names = [e["name"] for e in data["experts"]]
            self.assertEqual(len(names), len(set(names)))
            self.assertTrue(all(e["license"] == "apache-2.0" for e in data["experts"]))

        # Verify core/baseline.resolved_config accepts Qwen4Moe base + mixed Full/LoRA experts
        base_t = _make_qwen4_base_tensors(55)
        base_dir = self.root / "b_rc"
        full_dir = self.root / "f_rc"
        lora_dir = self.root / "l_rc"
        _write_full_ckpt(base_dir, base_t)
        for py_asset in ("encoding_qwen4.py", "processing_qwen4.py", "qwen4_detector.py", "tokenization_qwen4.py"):
            (base_dir / py_asset).write_text("# qwen4 sidecar\n", encoding="utf-8")
        base_ckpt = Checkpoint(base_dir)
        for py_asset in ("encoding_qwen4.py", "processing_qwen4.py", "qwen4_detector.py", "tokenization_qwen4.py"):
            self.assertIn(py_asset, base_ckpt.assets)
        _write_full_ckpt(full_dir, {k: (v.float() + 0.05).to(v.dtype) if v.is_floating_point() else v for k, v in base_t.items()})
        _write_lora_ckpt(
            lora_dir,
            {"peft_type": "LORA", "r": 2, "lora_alpha": 4},
            {
                "base_model.model.model.language_model.layers.1.self_attn.q_proj.lora_A.weight": torch.randn(2, 8),
                "base_model.model.model.language_model.layers.1.self_attn.q_proj.lora_B.weight": torch.randn(8, 2),
            },
        )
        req = {
            "method": "mean",
            "base": str(base_dir),
            "experts": [{"name": "e1", "path": str(full_dir)}, {"name": "e2", "path": str(lora_dir)}],
            "output": str(self.root / "out_rc/model"),
            "run": str(self.root / "out_rc"),
            "data": {},
            "samples_per_expert": 0,
            "seed": 42,
            "base_provenance": "unit test",
            "confirm_shared_base": True,
            "parameter_scope_name": "qwen4-moe",
            "parameter_scope_policy": scope.preset("qwen4-moe", "mean"),
            "scope": "e0_full_vlm_matched",
            "profile": "qwen35_dense_vlm",
        }
        cfg = baseline.resolved_config(req)
        self.assertEqual(req["profile"], "qwen4_moe_vlm")
        self.assertEqual(len(cfg["experts"]), 2)

    def test_qwen4_moe_replay_preserves_ple_and_offload_context(self):
        class _DummyQ4Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer_type = "full_attention"
                self.proj = torch.nn.Linear(8, 8, bias=False)
                self.seen_kw = None

            def forward(self, hidden_states, **kwargs):
                self.seen_kw = dict(kwargs)
                return self.proj(hidden_states)

        class _DummyQ4Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = type("Cfg", (), {"model_type": "qwen4_moe"})()
                self.model = torch.nn.Module()
                self.model.language_model = torch.nn.Module()
                self.model.language_model.layers = torch.nn.ModuleList([_DummyQ4Layer()])
                self._smb_offload = True
                self._smb_compute_device = torch.device("cpu")

        model = _DummyQ4Model()
        block = {"name": "model.language_model.layers.0", "family": "language"}
        cached = {
            "h": torch.randn(1, 4, 8),
            "kw": {
                "attention_mask": torch.ones(1, 1, 4, 4),
                "conv_mask": torch.ones(1, 4),
                "ple_input_ids": torch.tensor([[1, 2, 3, 4]]),
                "position_embeddings": (torch.ones(1, 4, 4), torch.zeros(1, 4, 4)),
                "past_key_values": None,
                "use_cache": False,
            },
        }
        with smb_adapter.active_block(model, block["name"]):
            out = smb_adapter.replay(model, block, cached)
        self.assertEqual(list(out["h"].shape), [1, 4, 8])
        seen = model.model.language_model.layers[0].seen_kw
        self.assertIn("ple_input_ids", seen)
        self.assertIn("conv_mask", seen)
        self.assertIsNotNone(seen["attention_mask"])
        self.assertIsNone(seen["cache"])
        self.assertNotIn("past_key_values", seen)
        self.assertNotIn("use_cache", seen)

    def test_streaming_wudi_parity_and_qwen4_moe_hybrid_end_to_end(self):
        from pmb import blocked_objective, kernels as pmb_kernels
        torch.manual_seed(101)
        base_m = torch.randn(16, 12, dtype=torch.float32)
        deltas = [torch.randn(16, 12, dtype=torch.float32) * 0.1 for _ in range(3)]
        ref = blocked_objective.solve(deltas, "wudi", steps=300, lr=1e-5, device=torch.device("cpu"))
        fast, meta = pmb_kernels.merge_matrix("wudi", base_m, deltas, {}, compact_svd=False)
        self.assertEqual(meta["variant"], "streaming_wudi_gram_adam")
        torch.testing.assert_close(fast, ref, rtol=1e-4, atol=1e-4)

        # Single active expert short-circuits cleanly
        one, one_meta = pmb_kernels.merge_matrix("wudi", base_m, [deltas[0]], {})
        self.assertEqual(one_meta["steps"], 0)
        torch.testing.assert_close(one, deltas[0], rtol=0, atol=0)

        # End-to-end streaming PMB WUDI on Qwen4-MoE hybrid Full+LoRA
        base_t = _make_qwen4_base_tensors(88)
        base_dir = self.root / "wudi_base"
        f1_dir = self.root / "wudi_f1"
        l1_dir = self.root / "wudi_l1"
        _write_full_ckpt(base_dir, base_t)
        _write_full_ckpt(f1_dir, {k: (v.float() + 0.08).to(v.dtype) if v.is_floating_point() else v.clone() for k, v in base_t.items()})
        _write_lora_ckpt(
            l1_dir,
            {"peft_type": "LORA", "r": 2, "lora_alpha": 4},
            {
                "base_model.model.model.language_model.layers.1.self_attn.q_proj.lora_A.weight": torch.randn(2, 8) * 0.1,
                "base_model.model.model.language_model.layers.1.self_attn.q_proj.lora_B.weight": torch.randn(8, 2) * 0.1,
            },
        )
        req = {
            "method": "wudi",
            "base": str(base_dir),
            "experts": [{"name": "f1", "path": str(f1_dir)}, {"name": "l1", "path": str(l1_dir)}],
            "output": str(self.root / "run_wudi" / "merged-wudi"),
            "run": str(self.root / "run_wudi"),
            "data": {},
            "samples_per_expert": 0,
            "seed": 42,
            "base_provenance": "unit test streaming wudi",
            "confirm_shared_base": True,
            "parameter_scope_name": "qwen4-moe",
            "parameter_scope_policy": scope.preset("qwen4-moe", "wudi"),
            "scope": "e0_full_vlm_matched",
            "profile": "qwen4_moe_vlm",
        }
        self.assertTrue(baseline._use_streaming_pmb_wudi(req))
        cfg = baseline.resolved_config(req)
        self.assertIn("svc", cfg["settings"])  # PMB config schema, not legacy wudi dict
        cfg_path = self.root / "wudi_cfg.json"
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        run_state = self.root / "run_wudi" / "state"
        pmb_engine.prepare(cfg_path, "wudi", run_state)
        pmb_engine.doctor(run_state, "cpu")
        rep = pmb_engine.merge(run_state, ["cpu"], subprocesses=False)
        self.assertEqual(rep["status"], "CHECKSUMS_VERIFIED_NOT_BUSINESS_EVALUATED")
        out = Checkpoint(self.root / "run_wudi" / "merged-wudi")
        self.assertEqual(len(out.specs), len(base_t))
        # Router protected -> exact base
        k_gate = "model.language_model.layers.0.mlp.gate.weight"
        torch.testing.assert_close(out.get(k_gate), base_t[k_gate], rtol=0, atol=0)

    def test_qwen4_moe_modulefit_block_stage_with_3d_moe_and_offload(self):
        from smb import modulefit as mf
        torch.manual_seed(99)

        class _Q4Experts(nn.Module):
            def __init__(self, E=4, h=8, ffn=6):
                super().__init__()
                self.gate_up_proj = nn.Parameter(torch.randn(E, 2 * ffn, h) * 0.2)
                self.down_proj = nn.Parameter(torch.randn(E, h, ffn) * 0.2)

            def forward(self, hidden_states, top_k_index, top_k_weights):
                B, S, H = hidden_states.shape
                flat_x = hidden_states.reshape(-1, H)
                flat_idx = top_k_index.reshape(-1, top_k_index.shape[-1])
                flat_w = top_k_weights.reshape(-1, top_k_weights.shape[-1])
                out = torch.zeros_like(flat_x)
                for e in range(self.gate_up_proj.shape[0]):
                    for k in range(flat_idx.shape[1]):
                        mask = flat_idx[:, k] == e
                        if mask.any():
                            xe = flat_x[mask]
                            gu = F.linear(xe, self.gate_up_proj[e])
                            g, u = gu.chunk(2, dim=-1)
                            ye = F.linear(F.silu(g) * u, self.down_proj[e])
                            out[mask] = out[mask] + ye * flat_w[mask, k:k + 1]
                return out.reshape(B, S, H)

        class _Q4Layer(nn.Module):
            def __init__(self):
                super().__init__()
                self.layer_type = "full_attention"
                self.self_attn = nn.Module()
                self.self_attn.q_proj = nn.Linear(8, 8, bias=False)
                self.mlp = nn.Module()
                self.mlp.experts = _Q4Experts(4, 8, 6)
                self.last_kw = None

            def forward(self, hidden_states, **kwargs):
                self.last_kw = dict(kwargs)
                q = self.self_attn.q_proj(hidden_states)
                # Route ONLY experts 0,1,2 -> expert 3 gets 0 tokens (tests allow_unused=True!)
                idx = torch.tensor([[[0, 1], [1, 2], [2, 0]]], dtype=torch.long, device=hidden_states.device)
                w = torch.full((1, 3, 2), 0.5, dtype=hidden_states.dtype, device=hidden_states.device)
                return q + self.mlp.experts(hidden_states, idx, w)

        class _Q4Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = type("Cfg", (), {"model_type": "qwen4_moe", "image_token_id": 99})()
                self.model = nn.Module()
                self.model.language_model = nn.Module()
                self.model.language_model.layers = nn.ModuleList([_Q4Layer()])
                self._smb_offload = True
                self._smb_compute_device = torch.device("cpu")

        model = _Q4Model().to(torch.bfloat16).eval()
        sd = {k: v.detach().contiguous() for k, v in model.state_dict().items()}
        base_dir, e1_dir, e2_dir = self.root / "mf_base", self.root / "mf_e1", self.root / "mf_e2"
        _write_full_ckpt(base_dir, sd)
        _write_full_ckpt(e1_dir, {k: (v.float() + 0.15).to(v.dtype) for k, v in sd.items()})
        _write_full_ckpt(e2_dir, {k: (v.float() - 0.05).to(v.dtype) for k, v in sd.items()})
        readers = load_inputs({
            "schema_version": 1,
            "base_path": str(base_dir),
            "experts": [{"id": "e1", "role": "e1", "path": str(e1_dir)}, {"id": "e2", "role": "e2", "path": str(e2_dir)}],
        })
        block = {
            "id": "000",
            "name": "model.language_model.layers.0",
            "family": "language",
            "linear_keys": [
                "model.language_model.layers.0.self_attn.q_proj.weight",
                "model.language_model.layers.0.mlp.experts.gate_up_proj",
                "model.language_model.layers.0.mlp.experts.down_proj",
            ],
        }
        rows = [{"id": "s0", "role": "e1", "images": []}, {"id": "s1", "role": "e2", "images": []}]
        kw = {
            "attention_mask": torch.ones(1, 1, 3, 3),
            "conv_mask": torch.ones(1, 3),
            "ple_input_ids": torch.tensor([[1, 2, 3]]),
        }
        cached = {
            "s0": {"h": torch.randn(1, 3, 8, dtype=torch.bfloat16), "kw": kw},
            "s1": {"h": torch.randn(1, 3, 8, dtype=torch.bfloat16), "kw": kw},
        }
        t_targets = mf.step_teacher_block([model], ["cpu"], None, block, cached, rows, ["e1", "e2"], readers, advance_cache=False, need_subtargets=False)
        self.assertEqual(t_targets["attn"], {})
        self.assertEqual(t_targets["mlp"], {})
        self.assertEqual(set(t_targets["block"].keys()), {"s0", "s1"})
        # Initialize student to mean of e1 & e2
        smb_adapter.install_source(model, readers[0], block["name"])
        token_meta = {
            "s0": {"weights": torch.full((3,), 1.0 / 3.0), "counts": torch.tensor([0, 3, 0]), "length": 3},
            "s1": {"weights": torch.full((3,), 1.0 / 3.0), "counts": torch.tensor([0, 3, 0]), "length": 3},
        }
        mf_cfg = mf.resolve_settings({"modulefit": {"steps": 10, "block_lr": 5e-3, "stages": ["block"]}})
        final_vals, rep = mf.refine_block(
            [model], ["cpu"], None,
            block=block, student_cached=cached, teacher_targets=t_targets,
            token_meta=token_meta, rows=rows, roles=["e1", "e2"],
            mf_cfg=mf_cfg, readers=readers,
        )
        self.assertEqual(rep["block"]["parameter_count"], 3)
        self.assertLess(rep["block"]["final_mean_loss"], rep["block"]["initial_mean_loss"])
        self.assertTrue(rep["block_progression"]["monotonic_down"])
        self.assertIn("ple_input_ids", model.model.language_model.layers[0].last_kw)
        self.assertEqual(list(final_vals["model.language_model.layers.0.mlp.experts.gate_up_proj"].shape), [4, 12, 8])
        self.assertTrue(all(torch.isfinite(v.float()).all() for v in final_vals.values()))


if __name__ == "__main__":
    unittest.main()
