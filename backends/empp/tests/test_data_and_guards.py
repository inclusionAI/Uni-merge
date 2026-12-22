import copy
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image
import sys as _sys
_REPO = str(Path(__file__).resolve().parents[3])
if _REPO not in _sys.path:
    _sys.path.insert(0, _REPO)
from core.checkpoint_audit.util import parse_json, validate_output
from empp.common import checked_tensors, read, save_tensors, sha, write
from empp.data import OCR_NATIVE, input_record, sample_source
from empp.prepare import validate_config
from empp.runtime import checked_loading
from empp.train import ordering

ROOT = Path(__file__).resolve().parents[1]


class DataGuardTests(unittest.TestCase):
    def test_answer_is_never_consumed(self):
        raw = {'messages': [{'role': 'user', 'content': '<image>Q?\nA. one\nB. two'},
                            {'role': 'assistant', 'content': 'A'}], 'images': ['/image.png']}
        first = input_record(raw, 'perception', 'train.jsonl', 1)
        raw['messages'][1]['content'] = 'B NEVER COPY THIS LABEL'
        self.assertEqual(first, input_record(raw, 'perception', 'train.jsonl', 1))
        self.assertFalse(first['reference_answer_consumed'])
        self.assertNotIn('answer', first)

    def test_ocr_native_no_reference(self):
        raw = {'messages': [{'role': 'user', 'content': '<image>' + sorted(OCR_NATIVE)[0]},
                            {'role': 'assistant', 'content': 'UNREVIEWED TRAIN LABEL'}], 'images': ['/a.png']}
        row = input_record(raw, 'ocr', 'train.jsonl', 1)
        self.assertEqual(row['question'],sorted(OCR_NATIVE)[0])
        self.assertNotIn('UNREVIEWED', json.dumps(row))

    def test_system_prompt_and_interleaved_images(self):
        content = 'Compare <image> with <image> in order.'
        messages = [{'role': 'system', 'content': 'Be concise.'},
                    {'role': 'user', 'content': content}]
        row = input_record({'messages': messages, 'images': ['/a', '/b']}, 'gui', 'train', 1)
        self.assertEqual(row['system'], 'Be concise.')
        self.assertEqual(row['question'], content)
        self.assertEqual(row['images'], ['/a', '/b'])
        with self.assertRaises(ValueError):
            input_record({'messages': messages, 'images': ['/a']}, 'gui', 'train', 1)

    def test_generic_ocr_task_preserved(self):
        row=input_record({'messages': [{'role': 'user', 'content': '<image>solve math'},
                          {'role': 'assistant','content':'PRIVATE'}], 'images': ['/a']}, 'ocr', 'train', 1)
        self.assertEqual(row['question'],'solve math')
        self.assertFalse(row['reference_answer_consumed'])
        self.assertNotIn('PRIVATE',json.dumps(row))

    def test_sampling_is_deterministic_and_full_stream(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); records = []
            for i in range(16):
                path = root / f'{i}.png'; Image.new('RGB', (3, 3), color=(i, 0, 0)).save(path)
                records.append({'messages': [{'role': 'user', 'content': '<image>Q?\nA. one\nB. two'},
                                              {'role': 'assistant', 'content': str(i)}], 'images': [str(path)]})
            source = root / 'train.jsonl'
            source.write_text(''.join(json.dumps(r) + '\n' for r in records))
            a, x = sample_source(source, 'perception', 5, 42)
            b, y = sample_source(source, 'perception', 5, 42)
            self.assertEqual(a, b); self.assertEqual(x, y)
            self.assertEqual(x['physical_lines'], 16)
            self.assertEqual(len({r['id'] for r in a}), 5)
            self.assertEqual(x['source_sha256'], sha(source))

    def test_insufficient_unique_images_stops(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); image = root / 'one.png'; Image.new('RGB', (3, 3)).save(image)
            raw = {'messages': [{'role': 'user', 'content': '<image>Q?\nA. one\nB. two'},
                                {'role': 'assistant'}], 'images': [str(image)]}
            path = root / 'train.jsonl'; path.write_text((json.dumps(raw) + '\n') * 3)
            with self.assertRaises(ValueError):
                sample_source(path, 'perception', 2, 42)

    def test_strict_duplicate_json_key(self):
        with self.assertRaises(ValueError):
            parse_json('{"a":1,"a":2}')

    def test_no_source_output_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for output in (root, root / 'child'):
                with self.assertRaises(ValueError):
                    validate_output(output, [root])

    def test_tensor_hash_tamper_rejected(self):
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'a.safetensors'
            checksum = save_tensors(path, {'a': torch.ones(3)})
            self.assertIn('a', checked_tensors(path, checksum))
            save_tensors(path, {'a': torch.zeros(3)})
            with self.assertRaises(ValueError):
                checked_tensors(path, checksum)

    def test_set_valued_loading_metadata_is_serializable(self):
        result = checked_loading({'missing_keys': set(), 'unexpected_keys': {'mtp.fc.weight'}})
        json.dumps(result)

    def test_non_mtp_or_missing_loading_keys_fail(self):
        for diagnostics in ({'missing_keys': {'a'}}, {'unexpected_keys': {'model.a'}}):
            with self.assertRaises(ValueError):
                checked_loading(diagnostics)

    def test_config_and_invalid_scope(self):
        cfg = read(ROOT / 'configs/online_pair.json'); validate_config(cfg)
        cfg['scope'] = 'all_unreviewed'
        with self.assertRaises(ValueError):
            validate_config(cfg)

    def test_label_or_test_calibration_mode_rejected(self):
        cfg = read(ROOT / 'configs/online_pair.json'); cfg['settings']['input_mode'] = 'ground_truth'
        with self.assertRaises(ValueError):
            validate_config(cfg)

    def test_balanced_repeatable_order(self):
        rows = [{'role': r, 'id': f'{r}{i}'} for r in ('perception', 'ocr') for i in range(5)]
        a = ordering(rows, 2, 42)
        self.assertEqual(a, ordering(rows, 2, 42))
        self.assertEqual([r['role'] for r in a], ['perception', 'ocr'] * 5)
        self.assertEqual(len({r['id'] for r in a}), 10)


if __name__ == '__main__':
    unittest.main()
