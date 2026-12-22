"""Real Qwen3.5 CPU pipeline, synthetic random checkpoints and image tensors.

GPU/capacity preflight and the image-text codec are mocked. Source audit, residual
bank, autograd, both training stages, state resume, export and reloading are real.
"""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import torch
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
from PIL import Image
from safetensors.torch import save_file

from empp.algorithm import install_mix
from empp.common import read, sha, write
from empp.data import OCR_NATIVE
from empp.prepare import prepare, load_run, verify_sources
from empp.runtime import forward_features, teacher_cache
from empp.train import doctor, train_stage
from empp.export import export_model, verify_export, inference_smoke

ROOT = Path(__file__).resolve().parents[1]


def tiny_config():
    return Qwen3_5Config(
        image_token_id=60, vision_start_token_id=61, vision_end_token_id=62, video_token_id=59,
        text_config={'vocab_size': 64, 'hidden_size': 32, 'intermediate_size': 64,
                     'num_hidden_layers': 2, 'num_attention_heads': 2, 'num_key_value_heads': 1,
                     'head_dim': 16, 'layer_types': ['linear_attention', 'full_attention'],
                     'linear_conv_kernel_dim': 4, 'linear_key_head_dim': 8, 'linear_value_head_dim': 8,
                     'linear_num_key_heads': 2, 'linear_num_value_heads': 2,
                     'max_position_embeddings': 128, 'partial_rotary_factor': 1.,
                     'bos_token_id': 1, 'eos_token_id': 2, 'pad_token_id': 0,
                     'rope_parameters': {'rope_type': 'default', 'rope_theta': 10000.,
                                         'mrope_section': [2, 3, 3], 'mrope_interleaved': True,
                                         'partial_rotary_factor': 1.}},
        vision_config={'depth': 1, 'hidden_size': 16, 'intermediate_size': 32, 'num_heads': 2,
                       'out_hidden_size': 32, 'patch_size': 2, 'temporal_patch_size': 1,
                       'spatial_merge_size': 2, 'num_position_embeddings': 16})


def tiny_inputs():
    return {'input_ids': torch.tensor([[5, 61, 60, 62, 8]]),
            'mm_token_type_ids': torch.tensor([[0, 0, 1, 0, 0]]),
            'attention_mask': torch.ones(1, 5, dtype=torch.long),
            'pixel_values': torch.arange(48).reshape(4, 12).float() / 48,
            'image_grid_thw': torch.tensor([[1, 2, 2]])}


def save_source_fixture(model, path):
    # Match the user's canonical on-disk keys. HF 5.5.4 save_pretrained can apply
    # reverse-conversion mappings that rename visual to language_model.visual.
    path.mkdir()
    model.config.architectures = ['Qwen3_5ForConditionalGeneration']
    model.config.save_pretrained(path)
    model.generation_config.save_pretrained(path)
    save_file({key: value.detach().clone().contiguous() for key, value in model.state_dict().items()},
              str(path / 'model.safetensors'))


class TinyPipelineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1); torch.manual_seed(42)

    def test_long_student_recomputation_preserves_outputs_and_gradients(self):
        from empp.student_activations import checkpoint_long_decoder
        cfg = tiny_config()
        cfg._attn_implementation = 'eager'
        reference = Qwen3_5ForConditionalGeneration(cfg).eval().requires_grad_(False)
        keys = ['model.visual.patch_embed.proj.weight', 'model.language_model.layers.0.mlp.down_proj.weight',
                'model.language_model.layers.1.self_attn.q_proj.weight']
        for key in keys:
            dict(reference.named_parameters())[key].requires_grad_(True)
        tested = copy.deepcopy(reference)
        for layer in tested.model.language_model.layers:
            layer.forward = checkpoint_long_decoder(layer.forward, min_tokens=1)
        def measure(model):
            with torch.autograd.graph.save_on_cpu():
                logits, hidden = forward_features(model, tiny_inputs())
                loss = logits.float().square().mean() + hidden.float().square().mean()
                loss.backward()
            gradients = [dict(model.named_parameters())[key].grad for key in keys]
            return logits.detach(), hidden.detach(), loss.detach(), gradients
        expected = measure(reference)
        actual = measure(tested)
        for x, y in zip(actual[:3], expected[:3]):
            torch.testing.assert_close(x, y, atol=0, rtol=0)
        for x, y in zip(actual[3], expected[3]):
            self.assertGreater(y.abs().sum().item(), 0)
            torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-9)

    def test_loaded_eager_model_tiles_long_queries(self):
        from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
        from empp.runtime import load_model
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'base'
            save_source_fixture(Qwen3_5ForConditionalGeneration(tiny_config()), path)
            run = {'config': {'base_path': str(path), 'seed': 42,
                              'settings': {'cpu_threads': 1, 'attention': 'eager'}}}
            model, _ = load_model(run, 'base', 'cpu')
            tokens = torch.tensor([[5, 6, 7, 8]])
            model.model.language_model.layers[1].self_attn.q_proj.weight.requires_grad_(True)
            with patch('backends.smb.smb.adapter._SCORE_TILE_BYTES', 1), patch.object(
                    qwen, 'eager_attention_forward', wraps=qwen.eager_attention_forward) as native:
                model(input_ids=tokens, use_cache=False).logits.float().sum().backward()
            self.assertEqual([call.args[1].shape[2] for call in native.call_args_list], [1] * 4)
            grad = model.model.language_model.layers[1].self_attn.q_proj.weight.grad
            self.assertTrue(torch.isfinite(grad).all())

    def test_real_qwen_frozen_raw_gradients_include_vision_merger_and_language(self):
        cfg = tiny_config(); cfg._attn_implementation = 'eager'
        model = Qwen3_5ForConditionalGeneration(cfg).eval().requires_grad_(False)
        keys = ['model.visual.patch_embed.proj.weight', 'model.visual.merger.linear_fc2.weight',
                'model.language_model.layers.0.mlp.down_proj.weight']
        # Resolve actual release-specific merger name rather than invent a production key.
        names = dict(model.named_parameters())
        keys[1] = next(k for k in names if k.startswith('model.visual.merger.') and
                       names[k].ndim == 2 and k.endswith('weight'))
        mixes = []
        for key in keys:
            original = names[key]
            mixes.append(install_mix(model, key, [torch.randn_like(original) * .02,
                                                 torch.randn_like(original) * .02], 1, .3))
        with torch.autograd.graph.save_on_cpu():
            logits, hidden = forward_features(model, tiny_inputs())
            (logits.float().square().mean() + hidden.float().square().mean()).backward()
        for mix in mixes:
            self.assertIsNotNone(mix.raw.grad)
            self.assertGreater(float(mix.raw.grad.abs().sum()), 0)

    def test_two_stages_resume_export_and_roundtrip(self):
        with tempfile.TemporaryDirectory(prefix='empp-tiny-') as tmp:
            root = Path(tmp); cfg = read(ROOT / 'configs/online_pair.json')
            cfg['compatibility'] = None; cfg['samples_per_domain'] = 1
            cfg['settings'] |= {'epochs': 2, 'accumulation': 2, 'cpu_threads': 1,
                                'input_mode': 'teacher_rollout', 'max_new_tokens': 3, 'max_shard_bytes': 9000}
            base = Qwen3_5ForConditionalGeneration(tiny_config()).eval()
            base.generation_config.forced_eos_token_id = 2
            base.generation_config.eos_token_id = 2
            base.generation_config.pad_token_id = 0
            base.generation_config.suppress_tokens = [59, 60, 61, 62]
            base_path = root / 'base'; save_source_fixture(base, base_path)
            cfg['base_path'] = str(base_path)
            for index, expert in enumerate(cfg['experts']):
                model = copy.deepcopy(base)
                with torch.no_grad():
                    for name, parameter in model.named_parameters():
                        # Keep expert fixture well conditioned, but distinct at all families.
                        if 'embed_tokens' not in name and 'lm_head' not in name:
                            parameter.add_(torch.randn_like(parameter) * .01 * (index + 1))
                path = root / expert['role']; save_source_fixture(model, path)
                expert['path'] = str(path)
                image_path = root / (expert['role'] + '.png')
                Image.new('RGB', (4, 4), (index * 40, 5, 10)).save(image_path)
                question = '<image>Q?\nA. one\nB. two' if index == 0 else '<image>' + sorted(OCR_NATIVE)[0]
                row = {'messages': [{'role': 'user', 'content': question},
                                    {'role': 'assistant', 'content': 'NEVER USED'}], 'images': [str(image_path)]}
                path_data = root / (expert['role'] + '.jsonl')
                path_data.write_text(json.dumps(row) + '\n')
                cfg['training_sources'][expert['role']] = str(path_data)
            config_path = root / 'config.json'; write(config_path, cfg)
            run_path = root / 'run'
            with (patch('empp.prepare.shutil.disk_usage', return_value=SimpleNamespace(free=1024**4)),
                  patch('transformers.AutoProcessor.from_pretrained'),
                  patch('empp.data.encode', side_effect=lambda *args: tiny_inputs())):
                prepare(config_path, run_path)
            original_hashes = load_run(run_path)['audit']['models']
            def decode(ids, **kwargs):
                return ' '.join(str(int(token)) for token in ids if int(token) not in (0, 1, 2))
            codec = SimpleNamespace(tokenizer=SimpleNamespace(decode=decode))
            with patch('empp.runtime.check_device', return_value=torch.device('cpu')), \
                 patch('transformers.AutoProcessor.from_pretrained', return_value=codec), \
                 patch('empp.runtime.encode', side_effect=lambda *a: tiny_inputs()):
                for role in ('perception', 'ocr'):
                    teacher_cache(run_path, role, 'cpu')
            with patch('empp.train.check_device', return_value=torch.device('cpu')):
                doctor(run_path, 'cpu')
                # Simulate interruption immediately AFTER an optimizer checkpoint was committed.
                from empp.train import coefficient_checkpoint
                calls = {'n': 0}
                def save_then_stop(*args, **kwargs):
                    coefficient_checkpoint(*args, **kwargs); calls['n'] += 1
                    if calls['n'] == 1:
                        raise RuntimeError('synthetic interruption after verified checkpoint')
                with patch('empp.train.coefficient_checkpoint', side_effect=save_then_stop):
                    with self.assertRaisesRegex(RuntimeError, 'synthetic interruption'):
                        train_stage(run_path, 'stage1', 'cpu')
                train_stage(run_path, 'stage1', 'cpu')
                train_stage(run_path, 'stage2', 'cpu')
                train_stage(run_path, 'stage2', 'cpu')  # completed-stage verification, no retrain
            out = root / 'export'
            export_model(run_path, 'stage2', out)
            verify_export(run_path, out)
            with patch('empp.export.check_device', return_value=torch.device('cpu')):
                inference_smoke(run_path, out, 'stage2', 'cpu')
            verify_sources(run_path)
            self.assertEqual(original_hashes, load_run(run_path)['audit']['models'])
            report = read(run_path / 'stage2-inference-smoke.json')
            self.assertEqual(len(report['results']), 2)
            self.assertTrue(all(max(r['max_abs_difference'].values()) == 0 for r in report['results']))
            self.assertGreater(read(run_path / 'stage2/_SUCCESS.json')['trainable_coefficients'], 0)
            index = read(out / 'model.safetensors.index.json')
            self.assertGreater(len(set(index['weight_map'].values())), 1)
            # Tampering fails closed rather than treating a marker as proof of integrity.
            (out / 'empp_manifest.json').write_text('{}')
            with self.assertRaises(ValueError):
                verify_export(run_path, out)


if __name__ == '__main__':
    unittest.main()
