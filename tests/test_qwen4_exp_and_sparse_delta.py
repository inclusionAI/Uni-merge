"""Comprehensive tests for Qwen4-Exp (Qwen3.8-Flash-Next) support, Zero-Copy SparseDeltaCheckpoint,
and shard-by-shard streaming extraction with bit-exact PMB/SMB parity."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import torch
import torch.nn as nn
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "backends/pmb", ROOT / "backends/smb", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from core import baseline, parameter_scope as scope, resource_probe
from core.checkpoint_audit.checkpoints import Checkpoint, load_inputs, open_expert_checkpoint, reader_touches_key
from core.checkpoint_audit.lora import LoRACheckpoint
from core.checkpoint_audit.sparse_delta import (
    SPARSE_DELTA_FORMAT,
    SPARSE_DELTA_MANIFEST,
    SparseDeltaCheckpoint,
    is_sparse_delta_dir,
)
from pmb import engine as pmb_engine
from smb import adapter as smb_adapter, cads_flow as cf, engine as smb_engine, modulefit as smb_modulefit
import extract_sparse_delta as esd


def _qwen4_exp_base_config():
    return {
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "model_type": "qwen4_exp",
        "tie_word_embeddings": False,
        "image_token_id": 15,
        "text_config": {
            "model_type": "qwen4_exp_text",
            "num_hidden_layers": 2,
            "hidden_size": 8,
            "moe_intermediate_size": 6,
            "shared_expert_intermediate_size": 6,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "max_position_embeddings": 128,
            "vocab_size": 16,
            "layer_types": ["linear_attention", "full_attention"],
        },
        "vision_config": {
            "model_type": "qwen4_exp",
            "depth": 1,
            "hidden_size": 4,
            "out_hidden_size": 8,
        },
    }


def _make_qwen4_exp_tensors(seed: int = 2026) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)

    def r(*shape):
        return (torch.randn(shape, generator=g) * 0.25).to(torch.bfloat16)

    return {
        "model.language_model.embed_tokens.weight": r(16, 8),
        "lm_head.weight": r(16, 8),
        "model.language_model.hyper_connection_mixer.hc_norm.weight": r(8),
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight": r(4, 8),
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": r(12, 8),
        "model.language_model.layers.0.linear_attn.out_proj.weight": r(8, 8),
        "model.language_model.layers.0.mlp.gate.weight": r(8, 8),
        "model.language_model.layers.0.mlp.shared_expert_gate.weight": r(1, 8),
        "model.language_model.layers.0.mlp.shared_expert.down_proj.weight": r(8, 6),
        "model.language_model.layers.0.mlp.experts.gate_up_proj": r(8, 12, 8),
        "model.language_model.layers.0.mlp.experts.down_proj": r(8, 8, 6),
        "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight": r(16, 8),
        "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_1.weight": r(16, 8),
        "model.language_model.layers.0.ple.ple_embedding.ngram_heads_offsets": torch.tensor([0, 4], dtype=torch.int64),
        "model.language_model.layers.0.ple.ple_embedding.ngram_heads_vocab_sizes": torch.tensor([16, 16], dtype=torch.int64),
        "model.language_model.layers.1.self_attn.q_proj.weight": r(8, 8),
        "model.language_model.layers.1.self_attn.indexer.index_qk_proj.weight": r(4, 8),
        "model.language_model.layers.1.mlp.gate.weight": r(8, 8),
        "model.language_model.layers.1.mlp.shared_expert.down_proj.weight": r(8, 6),
        "model.language_model.layers.1.mlp.experts.gate_up_proj": r(8, 12, 8),
        "model.language_model.layers.1.mlp.experts.down_proj": r(8, 8, 6),
        "model.visual.blocks.0.attn.qkv.weight": r(12, 4),
        "model.visual.merger.linear_fc1.weight": r(8, 4),
        "mtp.fc_hidden.weight": r(8, 8),
    }


def _write_sharded_ckpt(directory: Path, tensors: dict[str, torch.Tensor], cfg: dict | None = None, shards: int = 2):
    directory.mkdir(parents=True, exist_ok=True)
    keys = sorted(tensors.keys())
    if shards <= 1:
        save_file({k: tensors[k].contiguous() for k in keys}, str(directory / "model.safetensors"))
    else:
        chunk = max(1, (len(keys) + shards - 1) // shards)
        weight_map = {}
        groups = [keys[i : i + chunk] for i in range(0, len(keys), chunk)]
        total = len(groups)
        for idx, gkeys in enumerate(groups, start=1):
            fname = f"model-{idx:05d}-of-{total:05d}.safetensors"
            save_file({k: tensors[k].contiguous() for k in gkeys}, str(directory / fname))
            for k in gkeys:
                weight_map[k] = fname
        (directory / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2), encoding="utf-8"
        )
    (directory / "config.json").write_text(json.dumps(cfg or _qwen4_exp_base_config(), indent=2), encoding="utf-8")


def _write_lora_ckpt(directory: Path, adapter_cfg: dict, tensors: dict[str, torch.Tensor], subdir: str | None = None):
    target = directory / subdir if subdir else directory
    target.mkdir(parents=True, exist_ok=True)
    (target / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2), encoding="utf-8")
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(target / "adapter_model.safetensors"))


class TestQwen4ExpAndSparseDelta(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        self.base_tensors = _make_qwen4_exp_tensors(2026)
        self.base_dir = self.root / "base"
        _write_sharded_ckpt(self.base_dir, self.base_tensors, shards=2)
        self.base = Checkpoint(self.base_dir)

    def tearDown(self):
        self._tmp.cleanup()

    def _make_expert_1_surgical(self) -> dict[str, torch.Tensor]:
        """Like Darwin-180B-RSI-R3 + 2/8 sparse 3D slices: leaves PLE, vision, and layer-1 3D untouched."""
        t = {k: v.clone() for k, v in self.base_tensors.items()}
        g = torch.Generator().manual_seed(71)
        t["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"] = (
            t["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"].float() + 0.08 * torch.randn(12, 8, generator=g)
        ).to(torch.bfloat16)
        t["model.language_model.layers.0.mlp.shared_expert.down_proj.weight"] = (
            t["model.language_model.layers.0.mlp.shared_expert.down_proj.weight"].float() + 0.06 * torch.randn(8, 6, generator=g)
        ).to(torch.bfloat16)
        # Only experts 1 and 5 out of 8 changed (25% < 50% -> sparse_3d)
        gu = t["model.language_model.layers.0.mlp.experts.gate_up_proj"].float()
        gu[1] += 0.12 * torch.randn(12, 8, generator=g)
        gu[5] -= 0.09 * torch.randn(12, 8, generator=g)
        t["model.language_model.layers.0.mlp.experts.gate_up_proj"] = gu.to(torch.bfloat16)
        # Also modify MTP (must be excluded by exclude_prefixes=["mtp."])
        t["mtp.fc_hidden.weight"] = (t["mtp.fc_hidden.weight"].float() + 1.0).to(torch.bfloat16)
        return t

    def _make_expert_2_broad(self) -> dict[str, torch.Tensor]:
        """Modifies 6/8 experts on layer-0 down_proj (>=50% -> dense) and 3/8 on layer-0 gate_up_proj (<50% -> sparse_3d)."""
        t = {k: v.clone() for k, v in self.base_tensors.items()}
        g = torch.Generator().manual_seed(93)
        t["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"] = (
            t["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"].float() - 0.05 * torch.randn(12, 8, generator=g)
        ).to(torch.bfloat16)
        t["model.language_model.layers.1.self_attn.q_proj.weight"] = (
            t["model.language_model.layers.1.self_attn.q_proj.weight"].float() + 0.07 * torch.randn(8, 8, generator=g)
        ).to(torch.bfloat16)
        # 3 of 8 experts changed -> sparse_3d (overlaps idx 1 with E1, plus 2 & 7 unique)
        gu = t["model.language_model.layers.0.mlp.experts.gate_up_proj"].float()
        for e in (1, 2, 7):
            gu[e] += 0.10 * torch.randn(12, 8, generator=g)
        t["model.language_model.layers.0.mlp.experts.gate_up_proj"] = gu.to(torch.bfloat16)
        # 6 of 8 experts changed -> dense (75% >= 50%)
        dn = t["model.language_model.layers.0.mlp.experts.down_proj"].float()
        for e in (0, 1, 2, 3, 4, 6):
            dn[e] += 0.07 * torch.randn(8, 6, generator=g)
        t["model.language_model.layers.0.mlp.experts.down_proj"] = dn.to(torch.bfloat16)
        return t

    def test_qwen4_exp_presets_manifest_baseline_and_resource_probe(self):
        q4e_dir = ROOT / "configs/qwen4-exp"
        self.assertTrue(q4e_dir.is_dir())
        for method in baseline.METHODS:
            pol = scope.preset("qwen4-exp", method)
            self.assertEqual(pol["baseline"], method)
            self.assertTrue(pol.get("slice_3d_regex"))
            scope.activate(pol)
            # Router gates & PLE integer indices frozen
            self.assertFalse(scope.selected("model.language_model.layers.0.mlp.gate.weight", {"dtype": "BF16", "shape": [512, 2560]}))
            self.assertFalse(scope.selected("model.language_model.layers.0.mlp.shared_expert_gate.weight", {"dtype": "BF16", "shape": [1, 2560]}))
            self.assertFalse(scope.selected("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets", {"dtype": "I64", "shape": [4]}))
            self.assertFalse(scope.selected("mtp.fc_hidden.weight", {"dtype": "BF16", "shape": [2560, 2560]}))
            # 3D fused experts matched for 512E slicing
            self.assertTrue(scope.is_sliced_3d("model.language_model.layers.47.mlp.experts.gate_up_proj", {"dtype": "BF16", "shape": [512, 1024, 2560]}, pol))
            self.assertTrue(scope.is_sliced_3d("model.language_model.layers.47.mlp.experts.down_proj", {"dtype": "BF16", "shape": [512, 2560, 512]}, pol))
            # QSA indexer & hyper_connection selected
            self.assertTrue(scope.selected("model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight", {"dtype": "BF16", "shape": [256, 2560]}))
            self.assertTrue(scope.selected("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", {"dtype": "BF16", "shape": [4, 2560]}))

        # Audit General-7in1 (flagship) and General-9in1 manifests
        for fname, exp_n in (("experts_general7.json", 7), ("experts_general9.json", 9)):
            manifest = json.loads((q4e_dir / fname).read_text(encoding="utf-8"))
            self.assertEqual(manifest["base"], "Qwen/Qwen3.8-Flash-Next")
            self.assertEqual(manifest["model_type"], "qwen4_exp")
            self.assertEqual(manifest["parameter_scope"], "qwen4-exp")
            self.assertEqual(len(manifest["experts"]), exp_n)
            names = [e["name"] for e in manifest["experts"]]
            self.assertEqual(len(names), len(set(names)))
            self.assertTrue(all(e["license"] in ("qwen-community-1.0", "apache-2.0") for e in manifest["experts"]))
            self.assertIn("FINAL-Bench/Darwin-180B-RSI-R3", {e["repo"] for e in manifest["experts"]})
            self.assertIn("Blackfrost-AI/CYBER-FROST-3.8-BF16", {e["repo"] for e in manifest["experts"]})
            self.assertIn("LPFchan/Qwen3.8-Flash-Next-Multilingual-Fix-LoRA", {e["repo"] for e in manifest["experts"]})

        # Verify resource_probe block_offload excludes CPU-pinned PLE shards from GPU replica bytes
        cfg_cf = {
            "experts": [{"id": "e1"}, {"id": "e2"}],
            "samples_per_domain": 8,
            "parameter_scope_policy": scope.preset("qwen4-exp", "calibflow"),
            "settings": {"max_input_tokens": 128, "cads_flow": {"visual_policy": "exclude_text_only"}},
        }
        _, est = resource_probe.cads_memory(cfg_cf, self.base)
        self.assertTrue(est.get("block_offload"))
        expected_ple_bytes = 2 * (16 * 8 + 16 * 8)
        self.assertEqual(est.get("cpu_pinned_ple_bytes"), expected_ple_bytes)
        self.assertLess(est["gpu_replica_bytes"], est["replica_bytes"] - expected_ple_bytes + 1)

        # Verify adapter & modulefit model_type recognition
        self.assertTrue(smb_modulefit._is_qwen4_moe(type("M", (), {"config": type("C", (), {"model_type": "qwen4_exp"})()})()))
        cls = smb_adapter._resolve_model_class("qwen4_exp")
        self.assertIsNotNone(cls)
        smb_adapter.configure_cuda_cumsum_fallback("qwen4_exp")

        # Verify baseline.resolved_config accepts qwen4_exp + mixed SparseDelta + LoRA + Full
        exp1_dir = self.root / "exp1_full"
        _write_sharded_ckpt(exp1_dir, self._make_expert_1_surgical(), shards=2)
        sd1_dir = self.root / "exp1_sd"
        esd.extract_sparse_delta_local(self.base_dir, exp1_dir, sd1_dir, verify=True, verbose=False)
        lora_dir = self.root / "lpf_lora"
        _write_lora_ckpt(
            lora_dir,
            {"peft_type": "LORA", "r": 2, "lora_alpha": 2, "target_modules": ["lm_head"]},
            {
                "base_model.model.lm_head.lora_A.weight": torch.randn(2, 8),
                "base_model.model.lm_head.lora_B.weight": torch.randn(16, 2),
            },
            subdir="peft",
        )
        req = {
            "method": "wudi",
            "base": str(self.base_dir),
            "experts": [
                {"name": "sd1", "path": str(sd1_dir)},
                {"name": "lora_lm", "path": str(lora_dir)},
            ],
            "output": str(self.root / "out_q4e/model"),
            "run": str(self.root / "out_q4e"),
            "data": {},
            "samples_per_expert": 0,
            "seed": 42,
            "base_provenance": "unit test",
            "confirm_shared_base": True,
            "parameter_scope_name": "qwen4-exp",
            "parameter_scope_policy": scope.preset("qwen4-exp", "wudi"),
            "scope": "e0_full_vlm_matched",
            "profile": "qwen35_dense_vlm",
        }
        self.assertTrue(baseline._use_streaming_pmb_wudi(req))
        cfg = baseline.resolved_config(req)
        self.assertEqual(req["profile"], "qwen4_exp_vlm")
        self.assertEqual(len(cfg["experts"]), 2)

    def test_extract_sparse_delta_local_modes_verification_and_fail_closed(self):
        exp1_t = self._make_expert_1_surgical()
        exp1_dir = self.root / "exp1"
        _write_sharded_ckpt(exp1_dir, exp1_t, shards=2)

        # 1) Value mode (default): bit-exact 0.0 error, sparse_3d on 2/8 slices, skips identical tensors
        sd_val = self.root / "sd_val"
        manifest = esd.extract_sparse_delta_local(
            self.base_dir, exp1_dir, sd_val, max_shard_gb=0.00001, verify=True, verbose=False
        )
        self.assertEqual(manifest["format"], SPARSE_DELTA_FORMAT)
        self.assertEqual(manifest["stats"]["touched_tensors"], 3)
        self.assertEqual(manifest["stats"]["sparse_3d_tensors"], 1)
        self.assertEqual(manifest["stats"]["sparse_3d_changed_slices"], 2)
        self.assertEqual(manifest["stats"]["excluded_tensors"], 1)  # mtp.fc_hidden.weight
        self.assertGreaterEqual(manifest["stats"]["skipped_identical_tensors"], 19)
        self.assertTrue(manifest["verification"]["verified"])
        self.assertEqual(manifest["verification"]["max_abs_error"], 0.0)

        self.assertTrue(is_sparse_delta_dir(sd_val))
        with self.assertRaises(ValueError):
            Checkpoint(sd_val)  # fail-closed: cannot open directly without base

        reader = open_expert_checkpoint(sd_val, self.base)
        self.assertIsInstance(reader, SparseDeltaCheckpoint)
        self.assertTrue(reader.is_sparse_delta)
        self.assertTrue(reader.is_virtual_delta)
        self.assertFalse(reader.is_active_only)
        self.assertEqual(reader.participation_mode, "full")

        k_gu = "model.language_model.layers.0.mlp.experts.gate_up_proj"
        self.assertTrue(reader.has_delta(k_gu))
        self.assertTrue(reader.has_delta_slice(k_gu, 1))
        self.assertTrue(reader.has_delta_slice(k_gu, 5))
        self.assertFalse(reader.has_delta_slice(k_gu, 0))
        self.assertIsNone(reader.get_delta_slice(k_gu, 0))
        self.assertFalse(reader.has_delta("model.visual.blocks.0.attn.qkv.weight"))

        # Exact bit-for-bit equality for every non-MTP tensor & slice
        for key in self.base_tensors:
            if key.startswith("mtp."):
                continue
            self.assertTrue(torch.equal(reader.get(key), exp1_t[key]), f"mismatch on {key}")
        for e in range(8):
            d_slice = reader.get_delta_slice(k_gu, e)
            exp_diff = exp1_t[k_gu][e].float() - self.base_tensors[k_gu][e].float()
            if e in (1, 5):
                self.assertIsNotNone(d_slice)
                torch.testing.assert_close(d_slice, exp_diff, rtol=0, atol=0)
            else:
                self.assertIsNone(d_slice)
                self.assertEqual(float(exp_diff.abs().max().item()), 0.0)

        # 2) Delta mode (fp32 residual): exact reconstruction on both dense and sparse_3d
        sd_delta = self.root / "sd_delta"
        esd.extract_sparse_delta_local(
            self.base_dir,
            exp1_dir,
            sd_delta,
            storage_mode="delta",
            delta_dtype="fp32",
            participation_mode="active_only",
            verify=True,
            verbose=False,
        )
        r_delta = SparseDeltaCheckpoint(sd_delta, self.base)
        self.assertTrue(r_delta.is_active_only)
        self.assertTrue(reader_touches_key(r_delta, k_gu))
        self.assertFalse(reader_touches_key(r_delta, "model.visual.blocks.0.attn.qkv.weight"))
        for key in self.base_tensors:
            if key.startswith("mtp."):
                continue
            self.assertTrue(torch.equal(r_delta.get(key), exp1_t[key]), f"delta-mode mismatch on {key}")

        # 3) Dry-run writes nothing; delete-source removes expert only after verification
        sd_dry = self.root / "sd_dry"
        dry_m = esd.extract_sparse_delta_local(self.base_dir, exp1_dir, sd_dry, dry_run=True, verbose=False)
        self.assertEqual(dry_m["stats"]["touched_tensors"], 3)
        self.assertFalse(sd_dry.exists())

        exp_del = self.root / "exp_to_delete"
        _write_sharded_ckpt(exp_del, exp1_t, shards=1)
        sd_del = self.root / "sd_from_del"
        del_m = esd.extract_sparse_delta_local(
            self.base_dir, exp_del, sd_del, delete_source=True, verbose=False
        )
        self.assertTrue(del_m.get("source_deleted"))
        self.assertFalse(exp_del.exists())
        self.assertTrue(is_sparse_delta_dir(sd_del))

        # 4) Fail-closed checks: empty delta rejected; mismatched base_tensor_signature rejected
        exp_same = self.root / "exp_same"
        _write_sharded_ckpt(exp_same, self.base_tensors, shards=1)
        with self.assertRaises(ValueError):
            esd.extract_sparse_delta_local(self.base_dir, exp_same, self.root / "sd_empty", verbose=False)

        tampered_dir = self.root / "sd_tampered"
        shutil.copytree(sd_val, tampered_dir)
        m_doc = json.loads((tampered_dir / SPARSE_DELTA_MANIFEST).read_text(encoding="utf-8"))
        m_doc["base_tensor_signature"] = "0" * 64
        (tampered_dir / SPARSE_DELTA_MANIFEST).write_text(json.dumps(m_doc), encoding="utf-8")
        with self.assertRaises(ValueError):
            SparseDeltaCheckpoint(tampered_dir, self.base)

    def test_hf_streaming_extractor_single_shard_cleanup_and_resume(self):
        exp2_t = self._make_expert_2_broad()
        fake_remote = self.root / "fake_hf_remote"
        _write_sharded_ckpt(fake_remote, exp2_t, shards=3)
        staging = self.root / "staging"
        out_dir = self.root / "sd_streamed"

        download_log = []
        fail_on_second_shard = {"armed": True}

        def _fake_hf_dl(repo_id, filename, local_dir, revision=None, token=None):
            download_log.append(filename)
            # Fail once on the 2nd weight shard to test --resume recovery
            if fail_on_second_shard["armed"] and filename.endswith("-00002-of-00003.safetensors"):
                fail_on_second_shard["armed"] = False
                raise RuntimeError("simulated network drop on shard 2")
            dst = Path(local_dir) / filename
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(fake_remote / filename, dst)
            return dst

        with mock.patch.object(esd, "_hf_download_file", side_effect=_fake_hf_dl):
            with self.assertRaises(RuntimeError):
                esd.extract_sparse_delta_hf_streaming(
                    self.base_dir,
                    "org/Fake-Qwen3.8-Expert",
                    out_dir,
                    staging_dir=staging,
                    resume=True,
                    verbose=False,
                )
            # Shard 1 must already have been deleted from staging right after diffing!
            self.assertEqual(list(staging.glob("model-*.safetensors")), [])
            self.assertTrue((out_dir / ".extract_progress.json").is_file())

            # Resume finishes shards 2 and 3 without re-downloading shard 1
            before_resume_calls = len(download_log)
            manifest = esd.extract_sparse_delta_hf_streaming(
                self.base_dir,
                "org/Fake-Qwen3.8-Expert",
                out_dir,
                staging_dir=staging,
                resume=True,
                verify=True,
                verbose=False,
            )

        resumed_files = download_log[before_resume_calls:]
        self.assertNotIn("model-00001-of-00003.safetensors", resumed_files)
        self.assertIn("model-00002-of-00003.safetensors", resumed_files)
        self.assertIn("model-00003-of-00003.safetensors", resumed_files)
        # All weight shards deleted from staging and progress marker cleaned up
        self.assertEqual(list(staging.glob("model-*.safetensors")), [])
        self.assertFalse((out_dir / ".extract_progress.json").exists())
        self.assertTrue(manifest["verification"]["verified"])

        # Bit-exact parity with fake remote checkpoint
        reader = SparseDeltaCheckpoint(out_dir, self.base)
        for key in self.base_tensors:
            if key.startswith("mtp."):
                continue
            self.assertTrue(torch.equal(reader.get(key), exp2_t[key]), f"stream mismatch on {key}")

    def test_pmb_bit_exact_parity_and_active_only_zero_dilution(self):
        exp1_t = self._make_expert_1_surgical()
        exp2_t = self._make_expert_2_broad()
        exp1_dir, exp2_dir = self.root / "pmb_e1", self.root / "pmb_e2"
        _write_sharded_ckpt(exp1_dir, exp1_t, shards=2)
        _write_sharded_ckpt(exp2_dir, exp2_t, shards=2)

        sd1_full = self.root / "pmb_sd1_full"
        sd2_full = self.root / "pmb_sd2_full"
        sd1_act = self.root / "pmb_sd1_act"
        esd.extract_sparse_delta_local(self.base_dir, exp1_dir, sd1_full, participation_mode="full", verbose=False)
        esd.extract_sparse_delta_local(self.base_dir, exp2_dir, sd2_full, participation_mode="full", verbose=False)
        esd.extract_sparse_delta_local(self.base_dir, exp1_dir, sd1_act, participation_mode="active_only", verbose=False)

        for method in ("mean", "wudi"):
            pol = scope.preset("qwen4-exp", method)
            scope.activate(pol)

            def _make_state(e1_path, e2_path):
                cfg = {
                    "schema_version": 1,
                    "base_path": str(self.base_dir),
                    "experts": [
                        {"id": "e1", "role": "e1", "path": str(e1_path)},
                        {"id": "e2", "role": "e2", "path": str(e2_path)},
                    ],
                    "compatibility": None,
                    "scope": "e0_full_vlm_matched",
                    "base_provenance": "unit test",
                    "parameter_scope_policy": pol,
                    "settings": {
                        "dtype": "bfloat16",
                        "final_scale": 1.0,
                        "carrier_scale": 0.5,
                        "nonmatrix_rule": "mean_delta",
                        "svc": {"alpha": 0.5, "rank_tile": 8},
                        "csp": {"rank": 4},
                        "poe": {"block_rows": 4, "steps": 5, "jitter": 1e-4, "tol": 1e-5},
                    },
                }
                readers = load_inputs(cfg)
                return cfg, readers

            cfg_full, readers_full = _make_state(exp1_dir, exp2_dir)
            cfg_sd, readers_sd = _make_state(sd1_full, sd2_full)

            for key, spec in sorted(self.base.specs.items()):
                if key.startswith("mtp."):
                    continue
                action = (
                    "copy_base" if not scope.selected(key, spec)
                    else "expert_mean" if key in set(pol.get("expert_mean_keys", ()))
                    else "matrix_3d" if scope.is_sliced_3d(key, spec, pol)
                    else "matrix" if len(spec["shape"]) == 2
                    else "mean_delta"
                )
                row = {"key": key, "shape": spec["shape"], "dtype": spec["dtype"], "family": "language", "action": action}
                out_full, _ = pmb_engine.compute(row, readers_full, {"method": method, "config": cfg_full}, torch.device("cpu"))
                out_sd, meta_sd = pmb_engine.compute(row, readers_sd, {"method": method, "config": cfg_sd}, torch.device("cpu"))
                self.assertTrue(
                    torch.equal(out_full, out_sd),
                    f"PMB {method} parity failed on {key} ({action}): max_diff={(out_full.float()-out_sd.float()).abs().max().item()}",
                )
                if key.endswith("ngram_embedding.shard_0.weight"):
                    self.assertEqual(meta_sd["kernel"]["rule"], "zero_delta_skip")

            # Active-only zero-dilution test on layer-0 gate_up_proj slice 2 (only E2 touched slice 2; E1 untouched!)
            cfg_act, readers_act = _make_state(sd1_act, sd2_full)
            k_gu = "model.language_model.layers.0.mlp.experts.gate_up_proj"
            row_gu = {"key": k_gu, "shape": [8, 12, 8], "dtype": "BF16", "family": "language", "action": "matrix_3d"}
            out_act, _ = pmb_engine.compute(row_gu, readers_act, {"method": method, "config": cfg_act}, torch.device("cpu"))
            if method == "mean":
                # Slice 2: ONLY E2 touched it, E1 active_only skipped -> exact E2[2], zero dilution!
                self.assertTrue(torch.equal(out_act[2], exp2_t[k_gu][2]))
                # Slice 5: ONLY E1 touched it, E2 full participates with 0 delta -> 0.5*(base + E1)
                exp_s5 = (self.base_tensors[k_gu][5].float() + 0.5 * (exp1_t[k_gu][5].float() - self.base_tensors[k_gu][5].float())).to(torch.bfloat16)
                self.assertTrue(torch.equal(out_act[5], exp_s5))
                # Slice 0: untouched by both -> exact Base[0]
                self.assertTrue(torch.equal(out_act[0], self.base_tensors[k_gu][0]))

    def test_smb_tr_calibflow_and_regmean_parity_and_ple_zero_copy(self):
        exp1_t = self._make_expert_1_surgical()
        exp2_t = self._make_expert_2_broad()
        exp1_dir, exp2_dir = self.root / "smb_e1", self.root / "smb_e2"
        _write_sharded_ckpt(exp1_dir, exp1_t, shards=2)
        _write_sharded_ckpt(exp2_dir, exp2_t, shards=2)

        sd1_full = self.root / "smb_sd1_full"
        sd2_full = self.root / "smb_sd2_full"
        sd1_act = self.root / "smb_sd1_act"
        esd.extract_sparse_delta_local(self.base_dir, exp1_dir, sd1_full, participation_mode="full", verbose=False)
        esd.extract_sparse_delta_local(self.base_dir, exp2_dir, sd2_full, participation_mode="full", verbose=False)
        esd.extract_sparse_delta_local(self.base_dir, exp1_dir, sd1_act, participation_mode="active_only", verbose=False)

        k_lin = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
        k_gu = "model.language_model.layers.0.mlp.experts.gate_up_proj"
        k_dn = "model.language_model.layers.0.mlp.experts.down_proj"
        block = {
            "id": "000",
            "name": "model.language_model.layers.0",
            "family": "language",
            "linear_keys": [k_lin, k_gu, k_dn],
            "sliced_3d_keys": [k_gu, k_dn],
        }

        g = torch.Generator().manual_seed(404)
        def _spd(d):
            m = torch.randn(d, d, generator=g)
            return m.T @ m + 0.5 * torch.eye(d)

        stats = [
            {
                k_lin: {"gram": _spd(8), "tokens": 16, "prompts": 2},
                k_gu: {"grams_per_slice": [_spd(8) if e != 3 else None for e in range(8)], "tokens": 16, "prompts": 2},
                k_dn: {"grams_per_slice": [_spd(6) if e != 5 else None for e in range(8)], "tokens": 16, "prompts": 2},
            },
            {
                k_lin: {"gram": _spd(8), "tokens": 16, "prompts": 2},
                k_gu: {"grams_per_slice": [_spd(8) if e != 4 else None for e in range(8)], "tokens": 16, "prompts": 2},
                k_dn: {"grams_per_slice": [_spd(6) if e != 7 else None for e in range(8)], "tokens": 16, "prompts": 2},
            },
        ]
        gen_stats = {
            k_lin: {"gram": _spd(8), "tokens": 32, "prompts": 4},
            k_gu: {"grams_per_slice": [_spd(8) for _ in range(8)], "tokens": 32, "prompts": 4},
            k_dn: {"grams_per_slice": [_spd(6) for _ in range(8)], "tokens": 32, "prompts": 4},
        }
        settings = {
            "regmean_alpha": 0.9,
            "cads_flow": cf.resolve_settings(
                {
                    "cads_flow": {
                        "init_mode": "zero",
                        "lambda_gen": 1.0,
                        "trust_cap": 0.025,
                        "moe_lambda_ratio": 1.0,
                        "general_data": "/tmp/dummy_gen.jsonl",
                    }
                },
                "calibflow",
                base_path=str(self.base_dir),
            ),
        }

        readers_full = [self.base, Checkpoint(exp1_dir), Checkpoint(exp2_dir)]
        readers_sd = [self.base, SparseDeltaCheckpoint(sd1_full, self.base), SparseDeltaCheckpoint(sd2_full, self.base)]

        # 1) Exact bit-for-bit parity on TR-CalibFlow (2D + 3D sparse + 3D dense) and RegMean++
        for method in ("calibflow", "regmean-plusplus"):
            vals_full, _ = smb_engine.combine(
                block, stats, readers_full, method, settings, torch.device("cpu"),
                gen_stats=gen_stats if method == "calibflow" else None,
            )
            vals_sd, _ = smb_engine.combine(
                block, stats, readers_sd, method, settings, torch.device("cpu"),
                gen_stats=gen_stats if method == "calibflow" else None,
            )
            for k in (k_lin, k_gu, k_dn):
                self.assertTrue(
                    torch.equal(vals_full[k], vals_sd[k]),
                    f"SMB {method} parity failed on {k}: max_diff={(vals_full[k].float()-vals_sd[k].float()).abs().max().item()}",
                )

        # 2) Active-only per-slice non-dilution in solve_cads_flow_layer_3d
        r1_act = SparseDeltaCheckpoint(sd1_act, self.base)
        r2_sd = SparseDeltaCheckpoint(sd2_full, self.base)
        # Compare slice 2 (touched only by E2) with E1 active_only vs E2 alone
        merged_act, _ = cf.solve_cads_flow_layer_3d(
            self.base.get(k_gu).float(),
            [r1_act, r2_sd],
            [stats[0][k_gu]["grams_per_slice"], stats[1][k_gu]["grams_per_slice"]],
            settings["cads_flow"],
            method="calibflow",
            key=k_gu,
            general_grams_per_slice=gen_stats[k_gu]["grams_per_slice"],
            participating=[True, True],
        )
        merged_e2_only, _ = cf.solve_cads_flow_layer_3d(
            self.base.get(k_gu).float(),
            [r1_act, r2_sd],
            [stats[0][k_gu]["grams_per_slice"], stats[1][k_gu]["grams_per_slice"]],
            settings["cads_flow"],
            method="calibflow",
            key=k_gu,
            general_grams_per_slice=gen_stats[k_gu]["grams_per_slice"],
            participating=[False, True],
        )
        self.assertTrue(torch.equal(merged_act[2], merged_e2_only[2]))

        # 3) Zero-copy sharded PLE skip in install_source & fallback_value
        class _DummyPLEModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = nn.Module()
                self.model.language_model = nn.Module()
                layer0 = nn.Module()
                ple = nn.Module()
                ple_emb = nn.Module()
                ple_emb.ngram_embedding = nn.Embedding(32, 8)
                ple.ple_embedding = ple_emb
                layer0.ple = ple
                self.model.language_model.layers = nn.ModuleList([layer0])

        dummy = _DummyPLEModel()
        ple_key = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.weight"
        # Initialize as if base was already loaded
        dummy._smb_sharded_installed = {ple_key: str(self.base.root)}
        with mock.patch.object(self.base, "get", wraps=self.base.get) as spy_get:
            smb_adapter.install_source(dummy, readers_sd[1], prefix="model.language_model.layers.0.ple")
            # Untouched sharded PLE stays pinned to base.root with ZERO shard reads!
            self.assertEqual(dummy._smb_sharded_installed[ple_key], str(self.base.root))
            self.assertEqual(spy_get.call_count, 0)

        # fallback_value on untouched PLE shard reads base ONLY ONCE (not 1 + K times!)
        ple_shard_key = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight"
        row_ple = {"key": ple_shard_key, "action": "mean_delta", "dtype": "BF16", "source_dtype": "BF16", "family": "language"}
        with mock.patch.object(self.base, "get", wraps=self.base.get) as spy_get:
            out_ple = smb_adapter.fallback_value(row_ple, readers_sd)
            self.assertEqual(spy_get.call_count, 1)
            self.assertTrue(torch.equal(out_ple, self.base_tensors[ple_shard_key]))

    def test_extract_sparse_delta_cli_end_to_end(self):
        import subprocess

        exp1_dir = self.root / "cli_exp1"
        _write_sharded_ckpt(exp1_dir, self._make_expert_1_surgical(), shards=2)
        out_dir = self.root / "cli_sd1"
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/extract_sparse_delta.py"),
                "--base",
                str(self.base_dir),
                "--expert",
                str(exp1_dir),
                "--output",
                str(out_dir),
                "--verify",
                "--quiet",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        summary = json.loads(proc.stdout)
        self.assertEqual(summary["format"], SPARSE_DELTA_FORMAT)
        self.assertEqual(summary["stats"]["touched_tensors"], 3)
        self.assertTrue(summary["verification"]["verified"])
        self.assertEqual(summary["verification"]["max_abs_error"], 0.0)


if __name__ == "__main__":
    unittest.main()
