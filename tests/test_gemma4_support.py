"""Tests for native Gemma-4 (gemma4_unified / gemma4) PMB + SMB merging support."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn as nn
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backends" / "smb"))
sys.path.insert(0, str(ROOT / "backends" / "pmb"))

from core import baseline, parameter_scope
from core.checkpoint_audit.checkpoints import Checkpoint, validate_pair
from smb import adapter, common as smb_common, data as smb_data, engine as smb_engine
from pmb import common as pmb_common


class _FakeRotary(nn.Module):
    def forward(self, h, position_ids, layer_type=None):
        tag = 2.0 if layer_type == "full_attention" else 1.0
        cos = torch.full((1, h.shape[1], h.shape[2]), tag, device=h.device, dtype=h.dtype)
        return cos, cos * 0.5


class _FakeGemma4Layer(nn.Module):
    def __init__(self, d_model: int, layer_type: str):
        super().__init__()
        self.layer_type = layer_type
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.self_attn.k_proj = nn.Linear(d_model, d_model, bias=False)
        if layer_type == "sliding_attention":
            self.self_attn.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.self_attn.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(d_model, d_model * 2, bias=False)
        self.mlp.up_proj = nn.Linear(d_model, d_model * 2, bias=False)
        self.mlp.down_proj = nn.Linear(d_model * 2, d_model, bias=False)
        self.last_kw = None

    def forward(self, h, **kw):
        self.last_kw = dict(kw)
        q = self.self_attn.q_proj(h)
        k = self.self_attn.k_proj(h)
        v = self.self_attn.v_proj(h) if hasattr(self.self_attn, "v_proj") else k
        attn_out = self.self_attn.o_proj((q + v) * 0.5)
        ff = self.mlp.down_proj(torch.relu(self.mlp.gate_proj(h + attn_out)) * self.mlp.up_proj(h + attn_out))
        return h + ff


class _FakeGemma4UnifiedModel(nn.Module):
    def __init__(self, d_model: int = 8, vocab: int = 16):
        super().__init__()
        self.config = SimpleNamespace(
            model_type="gemma4_unified",
            tie_word_embeddings=True,
            text_config=SimpleNamespace(
                model_type="gemma4_unified_text",
                hidden_size=d_model,
                num_hidden_layers=2,
                layer_types=["sliding_attention", "full_attention"],
                tie_word_embeddings=True,
                sliding_window=1024,
            ),
        )
        self.model = nn.Module()
        self.model.vision_embedder = nn.Module()
        self.model.vision_embedder.patch_dense = nn.Linear(4, d_model, bias=True)
        self.model.embed_vision = nn.Module()
        self.model.embed_vision.embedding_projection = nn.Linear(d_model, d_model, bias=False)
        self.model.embed_audio = nn.Module()
        self.model.embed_audio.embedding_projection = nn.Linear(4, d_model, bias=False)
        self.model.language_model = nn.Module()
        self.model.language_model.embed_tokens = nn.Embedding(vocab, d_model)
        self.model.language_model.rotary_emb = _FakeRotary()
        self.model.language_model.layers = nn.ModuleList([
            _FakeGemma4Layer(d_model, "sliding_attention"),
            _FakeGemma4Layer(d_model, "full_attention"),
        ])
        self.model.language_model.norm = nn.LayerNorm(d_model)


def _write_gemma4_ckpt(directory: Path, *, include_lm_head: bool, extra_key: str | None = None, delta: float = 0.0) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "gemma4_unified",
        "architectures": ["Gemma4UnifiedForConditionalGeneration"],
        "tie_word_embeddings": True,
        "text_config": {
            "model_type": "gemma4_unified_text",
            "hidden_size": 8,
            "num_hidden_layers": 2,
            "max_position_embeddings": 262144,
            "tie_word_embeddings": True,
            "layer_types": ["sliding_attention", "full_attention"],
        },
    }
    (directory / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    tensors = {
        "model.embed_audio.embedding_projection.weight": torch.zeros(8, 4, dtype=torch.bfloat16),
        "model.embed_vision.embedding_projection.weight": torch.full((8, 8), delta, dtype=torch.bfloat16),
        "model.vision_embedder.patch_dense.weight": torch.full((8, 4), delta, dtype=torch.bfloat16),
        "model.vision_embedder.patch_dense.bias": torch.zeros(8, dtype=torch.bfloat16),
        "model.language_model.embed_tokens.weight": torch.full((16, 8), delta, dtype=torch.bfloat16),
        "model.language_model.layers.0.self_attn.q_proj.weight": torch.full((8, 8), delta, dtype=torch.bfloat16),
        "model.language_model.layers.0.self_attn.k_proj.weight": torch.full((8, 8), delta, dtype=torch.bfloat16),
        "model.language_model.layers.0.self_attn.v_proj.weight": torch.full((8, 8), delta, dtype=torch.bfloat16),
        "model.language_model.layers.0.self_attn.o_proj.weight": torch.full((8, 8), delta, dtype=torch.bfloat16),
        "model.language_model.layers.0.mlp.gate_proj.weight": torch.full((16, 8), delta, dtype=torch.bfloat16),
        "model.language_model.layers.0.mlp.up_proj.weight": torch.full((16, 8), delta, dtype=torch.bfloat16),
        "model.language_model.layers.0.mlp.down_proj.weight": torch.full((8, 16), delta, dtype=torch.bfloat16),
        "model.language_model.layers.1.self_attn.q_proj.weight": torch.full((8, 8), delta, dtype=torch.bfloat16),
        "model.language_model.layers.1.self_attn.k_proj.weight": torch.full((8, 8), delta, dtype=torch.bfloat16),
        "model.language_model.layers.1.self_attn.o_proj.weight": torch.full((8, 8), delta, dtype=torch.bfloat16),
        "model.language_model.layers.1.mlp.gate_proj.weight": torch.full((16, 8), delta, dtype=torch.bfloat16),
        "model.language_model.layers.1.mlp.up_proj.weight": torch.full((16, 8), delta, dtype=torch.bfloat16),
        "model.language_model.layers.1.mlp.down_proj.weight": torch.full((8, 16), delta, dtype=torch.bfloat16),
        "model.language_model.norm.weight": torch.ones(8, dtype=torch.bfloat16),
    }
    if include_lm_head:
        tensors["lm_head.weight"] = torch.full((16, 8), delta, dtype=torch.bfloat16)
    if extra_key is not None:
        tensors[extra_key] = torch.zeros(4, 4, dtype=torch.bfloat16)
    save_file(tensors, str(directory / "model.safetensors"))


class Gemma4SupportTests(unittest.TestCase):
    def setUp(self):
        self.old_scope = parameter_scope.os.environ.get("MERGE_PARAMETER_SCOPE_JSON")

    def tearDown(self):
        if self.old_scope is None:
            parameter_scope.os.environ.pop("MERGE_PARAMETER_SCOPE_JSON", None)
        else:
            parameter_scope.os.environ["MERGE_PARAMETER_SCOPE_JSON"] = self.old_scope

    def test_architectures_and_presets(self):
        archs = baseline.SUPPORTED_BASE_ARCHITECTURES
        self.assertEqual(archs[("gemma4_unified", ("Gemma4UnifiedForConditionalGeneration",))], "gemma4_dense_vlm")
        self.assertEqual(archs[("gemma4", ("Gemma4ForConditionalGeneration",))], "gemma4_dense_vlm")
        self.assertIn("gemma4_unified", adapter.SUPPORTED_SMB_MODEL_TYPES)
        self.assertIn("gemma4", adapter.SUPPORTED_SMB_MODEL_TYPES)

        preset_dir = ROOT / "configs" / "gemma4"
        files = sorted(p.stem for p in preset_dir.glob("*.json"))
        self.assertEqual(files, sorted(baseline.METHODS))
        for method in baseline.METHODS:
            pol = parameter_scope.preset("gemma4", method)
            self.assertEqual(pol["baseline"], method)
            self.assertIn("model.embed_audio.", pol["exclude_prefixes"])
            self.assertIn("model.audio_tower.", pol["exclude_prefixes"])

    def test_family_classification_for_gemma4_keys(self):
        cases = {
            "model.vision_embedder.patch_dense.weight": "vision",
            "model.vision_tower.encoder.layers.0.fc1.weight": "vision",
            "model.embed_vision.embedding_projection.weight": "merger",
            "model.multi_modal_projector.linear.weight": "merger",
            "model.embed_audio.embedding_projection.weight": "audio",
            "model.audio_tower.layers.0.proj.weight": "audio",
            "model.language_model.layers.0.self_attn.q_proj.weight": "language",
        }
        for key, want in cases.items():
            self.assertEqual(smb_common.family(key), want, key)
            self.assertEqual(pmb_common.family(key), want, key)

    def test_tied_lm_head_contract_passes_and_fails_closed_on_other_keys(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_dir = root / "base"
            exp_a = root / "exp_a"
            exp_b = root / "exp_b"
            bad_exp = root / "bad_exp"
            _write_gemma4_ckpt(base_dir, include_lm_head=False, delta=0.0)
            _write_gemma4_ckpt(exp_a, include_lm_head=True, delta=0.1)
            _write_gemma4_ckpt(exp_b, include_lm_head=True, delta=0.2)
            _write_gemma4_ckpt(bad_exp, include_lm_head=True, extra_key="model.unknown.weight", delta=0.1)

            base_reader = Checkpoint(base_dir)
            r_a, r_b = Checkpoint(exp_a), Checkpoint(exp_b)
            report = validate_pair([base_reader, r_a, r_b], {"parameter_scope_policy": parameter_scope.preset("gemma4", "calibflow")})
            self.assertTrue(all(d.get("tied_lm_head_ignored") for d in report["differences"]))
            self.assertIn("lm_head.", r_a.exclude_prefixes)

            with self.assertRaisesRegex(ValueError, "tensor keys differ"):
                validate_pair([base_reader, Checkpoint(bad_exp)], {"parameter_scope_policy": parameter_scope.preset("gemma4", "calibflow")})

    def test_inventory_and_hybrid_replay_on_gemma4_unified(self):
        model = _FakeGemma4UnifiedModel(d_model=8, vocab=16)
        specs = {
            k: {"shape": list(v.shape), "dtype": "BF16"}
            for k, v in model.state_dict().items()
        }
        parameter_scope.activate(parameter_scope.preset("gemma4", "calibflow"))
        blocks, rows = adapter.inventory(model, specs, solve_external_tables=True)
        block_names = [b["name"] for b in blocks]
        self.assertEqual(block_names, [
            "model.language_model.embed_tokens",
            "model.language_model.layers.0",
            "model.language_model.layers.1",
        ])
        by_key = {r["key"]: r for r in rows}
        self.assertEqual(by_key["model.embed_audio.embedding_projection.weight"]["action"], "copy_base")
        self.assertEqual(by_key["model.embed_vision.embedding_projection.weight"]["action"], "mean_delta")
        self.assertEqual(by_key["model.vision_embedder.patch_dense.weight"]["action"], "mean_delta")
        self.assertEqual(len(blocks[1]["linear_keys"]), 7)  # sliding_attention has v_proj
        self.assertEqual(len(blocks[2]["linear_keys"]), 6)  # full_attention k_eq_v omits v_proj

        # Replay sliding layer 0 and full layer 1: verify rotary_emb refreshes per layer_type
        cached = {
            "h": torch.ones(1, 4, 8),
            "kw": {"position_ids": torch.arange(4).unsqueeze(0)},
        }
        out0 = adapter.replay(model, blocks[1], cached)
        out1 = adapter.replay(model, blocks[2], out0)
        self.assertEqual(tuple(out1["h"].shape), (1, 4, 8))
        self.assertEqual(float(model.model.language_model.layers[0].last_kw["position_embeddings"][0][0, 0, 0]), 1.0)
        self.assertEqual(float(model.model.language_model.layers[1].last_kw["position_embeddings"][0][0, 0, 0]), 2.0)

    def test_gemma4_layer_kwargs_resolves_layer_idx_and_is_sliding_without_layer_type(self):
        """Transformers 5.5.4 Gemma4TextDecoderLayer omits .layer_type; resolve via layer_idx or is_sliding."""
        class _DimAwareRotary(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("inv_freq", torch.ones(4))

            def forward(self, h, position_ids, layer_type=None):
                head_dim = 16 if layer_type == "full_attention" else 8
                cos = torch.full((1, h.shape[1], head_dim), float(head_dim), device=h.device, dtype=h.dtype)
                return cos, cos * 0.5

        model = _FakeGemma4UnifiedModel(d_model=8, vocab=16)
        model.config.model_type = "gemma4"
        model.model.language_model.rotary_emb = _DimAwareRotary()
        # Strip .layer_type from both layers to mirror Gemma4TextDecoderLayer in transformers 5.5.4
        l0, l1 = model.model.language_model.layers[0], model.model.language_model.layers[1]
        delattr(l0, "layer_type")
        delattr(l1, "layer_type")
        l0.layer_idx = 0
        l1.self_attn.is_sliding = False  # fallback path when layer_idx is absent

        h = torch.ones(1, 4, 8)
        kw0 = adapter.gemma4_layer_kwargs(model, l0, h, {"position_ids": torch.arange(4).unsqueeze(0)}, torch.device("cpu"))
        kw1 = adapter.gemma4_layer_kwargs(model, l1, h, {"position_ids": torch.arange(4).unsqueeze(0)}, torch.device("cpu"))
        self.assertEqual(tuple(kw0["position_embeddings"][0].shape), (1, 4, 8))
        self.assertEqual(tuple(kw1["position_embeddings"][0].shape), (1, 4, 16))
        self.assertIn("gemma4_text", adapter.GEMMA4_MODEL_TYPES)

    def test_gemma4_encode_and_validate_without_image_grid_thw(self):
        from PIL import Image

        class _FakeGemma4Processor:
            image_processor = object()

            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
                return "<bos>user\n<image>describe\nmodel\n"

            def __call__(self, text=None, images=None, return_tensors="pt"):
                return {
                    "input_ids": torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
                    "attention_mask": torch.ones(1, 4, dtype=torch.long),
                    "pixel_values": torch.ones(1, 3, 16, 16, dtype=torch.float32),
                }

        with tempfile.TemporaryDirectory() as td:
            img_path = Path(td) / "sample.png"
            Image.new("RGB", (16, 16), color=(128, 64, 32)).save(img_path)
            row = {"id": "g4_0", "question": "describe", "images": [str(img_path)], "system": None}
            settings = {"max_pixels": 100000, "max_input_tokens": 512}
            enc = smb_data.encode(_FakeGemma4Processor(), row, settings, require_image_grid_thw=False)
            self.assertIn("pixel_values", enc)
            self.assertNotIn("image_grid_thw", enc)
            # Gemma-4 validation passes without image_grid_thw; Qwen default still requires it
            smb_engine.validate_encoded(enc, "g4_0", settings, has_images=True, require_image_grid_thw=False)
            with self.assertRaisesRegex(ValueError, "missing encoded input fields"):
                smb_engine.validate_encoded(enc, "g4_0", settings, has_images=True, require_image_grid_thw=True)

    def test_text_only_base_top_level_max_position_embeddings_and_gemma4_text(self):
        import subprocess
        from core import baseline as core_baseline

        self.assertIn(("gemma4_text", ("Gemma4ForCausalLM",)), core_baseline.SUPPORTED_BASE_ARCHITECTURES)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            bdir = root / "base"
            bdir.mkdir()
            (bdir / "config.json").write_text(
                json.dumps({"model_type": "qwen3_moe", "architectures": ["Qwen3MoeForCausalLM"], "max_position_embeddings": 32768})
            )
            data = root / "sample.jsonl"
            data.write_text('{"question":"hi"}\n' * 4)
            out_dir = root / "runs" / "out" / "model"
            proc = subprocess.run(
                [
                    sys.executable, "-B", "core/baseline.py", "plan", "--method", "invspec",
                    "--base", str(bdir), "--expert", "a=/m/a", "--expert", "b=/m/b",
                    "--data", f"a={data}", "--data", f"b={data}", "--gpus", "0", "--output", str(out_dir),
                ],
                cwd=ROOT, capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            plan = json.loads(proc.stdout.splitlines()[-1])
            self.assertEqual(plan["settings"]["max_input_tokens"], 32768)


if __name__ == "__main__":
    unittest.main()
