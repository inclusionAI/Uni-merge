"""Full-stream deterministic sampling of TRAIN inputs. Assistant labels are ignored."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

_repo = str(Path(__file__).resolve().parents[3])
if _repo not in sys.path:
    sys.path.append(_repo)
from core.calibration_inputs import first_prompt
import random
import re

from .common import event, sha

OCR_NATIVE = {
    "识别图中的文字，把思考过程放在<analyze></analyze>中，把识别的到文字放在<answer></answer>中。",
    "识别图中的文字，把思考过程放在<analyze></analyze>中，把识别到的文字放在<answer></answer>中。",
}
OCR_PLAIN = "识别图中的文字，只输出识别到的文字，不要输出解释或标签。"


def input_record(raw, role, source, line):
    system, question = first_prompt(raw)
    images = raw.get('images', [])
    if not isinstance(images, list):
        raise ValueError('requires_image_list')
    if '<image>' in question:
        match = re.match(r'^(?:\s*<image>\s*)+', question)
        if not images or question.count('<image>') != len(images):
            raise ValueError('image_placeholder_count_mismatch')
        if match and '<image>' not in question[match.end():]:
            question = question[match.end():].strip()
    if not question.strip() or any(not isinstance(p, str) or not Path(p).is_absolute() for p in images):
        raise ValueError('empty_question_or_nonlocal_image')
    return {'id': f'{role}_{line}', 'role': role, 'question': question, 'images': images,
            'system': system, 'source': str(source), 'source_line': line, 'source_split': 'expert_training',
            'reference_answer_consumed': False}


def role_seed(seed, role, position, mode='role_hash'):
    if mode in ('position', 'legacy'):
        return seed + position
    if mode != 'role_hash':
        raise ValueError('unknown sample seed mode: ' + str(mode))
    return int.from_bytes(hashlib.sha256(f'{seed}:{role}'.encode()).digest()[:4], 'big')


def sample_source(path, role, quota, seed, *, require_unique_images=False, legacy=False):
    path = Path(path).resolve(strict=True)
    rng = random.Random(seed)
    pool, eligible, rejected = [], 0, Counter()
    capacity = max(4 * quota, 40)
    checksum = hashlib.sha256()
    event('scan_training_inputs', role=role, path=str(path), quota=quota)
    before = path.stat()
    lineno = offset = 0
    with path.open('rb') as stream:
        for lineno, raw in enumerate(stream, 1):
            checksum.update(raw)
            start = offset
            offset += len(raw)
            try:
                input_record(json.loads(raw), role, path, lineno)
            except (ValueError, TypeError, AttributeError):
                rejected['schema_not_supported'] += 1
                continue
            eligible += 1
            # Keep only offsets. The default permutation is quota-independent.
            # Legacy mode preserves the original positional-seed reservoir.
            if not legacy or len(pool) < capacity:
                pool.append((lineno, start))
            else:
                chosen = rng.randrange(eligible)
                if chosen < capacity:
                    pool[chosen] = (lineno, start)
        rng.shuffle(pool)
        selected = _select_rows(stream, pool, path, role, quota, require_unique_images, rejected)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('training source changed during full scan')
    if len(selected) != quota:
        raise ValueError(f'{role}: only {len(selected)}/{quota} usable inputs; no silent smaller run')
    info = {'path': str(path), 'source_sha256': checksum.hexdigest(),
            'bytes': after.st_size, 'mtime_ns': after.st_mtime_ns,
            'physical_lines': lineno, 'schema_eligible': eligible, 'sample_seed': seed,
            'rejections': dict(rejected), 'sampled': len(selected),
            'sampling': ('full_stream_reservoir_then_random_order_image_validation' if legacy
                         else 'shuffled_eligible_offsets_then_image_validation'),
            'require_unique_images': require_unique_images,
            'references_used': False, 'split': 'expert_training_not_independent_test'}
    event('training_sample_frozen', role=role, count=len(selected), eligible=eligible)
    return selected, info


def _select_rows(stream, pool, path, role, quota, require_unique_images, rejected):
    selected, used_images, used_text = [], set(), set()
    for lineno, start in pool:
        stream.seek(start)
        row = input_record(json.loads(stream.readline()), role, path, lineno)
        identities = {}
        try:
            for name in row['images']:
                from PIL import Image
                image_path = Path(name).resolve(strict=True)
                checksum_image = sha(image_path)
                with Image.open(image_path) as image:
                    image.verify()
                with Image.open(image_path) as image:
                    image.load()
                identities[str(image_path)] = checksum_image
        except (OSError, ValueError, SyntaxError):
            rejected['candidate_image_unavailable_or_corrupt'] += 1
            continue
        if require_unique_images and not used_images.isdisjoint(identities.values()):
            rejected['duplicate_image_bytes'] += 1
            continue
        if not identities:
            prompt = (row['system'], row['question'])
            if prompt in used_text:
                rejected['duplicate_text_prompt'] += 1
                continue
            used_text.add(prompt)
        if require_unique_images:
            used_images.update(identities.values())
        selected.append(row | {'images': list(identities), 'image_sha256': identities})
        if len(selected) == quota:
            break
    return selected


def check_images(rows):
    for row in rows:
        for path, expected in row['image_sha256'].items():
            if sha(path) != expected:
                raise ValueError('calibration image changed: ' + path)


def encode(processor, row, settings, *, require_image_grid_thw=True):
    from PIL import Image
    question = row['question']
    is_text_only_tok = (getattr(processor, 'image_processor', None) is None
                        and not hasattr(processor, 'tokenizer'))
    if is_text_only_tok:
        if row['images']:
            raise ValueError('text-only CausalLM tokenizer cannot encode multimodal image rows: ' + row['id'])
        messages = [{'role': 'user', 'content': question}]
        if row.get('system') is not None:
            messages.insert(0, {'role': 'system', 'content': row['system']})
        try:
            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        encoded = processor([text], return_tensors='pt')
    else:
        if '<image>' in question:
            parts = question.split('<image>')
            content = []
            for i, part in enumerate(parts):
                if part:
                    content.append({'type': 'text', 'text': part})
                if i < len(row['images']):
                    content.append({'type': 'image', 'image': row['images'][i]})
        else:
            content = [{'type': 'image', 'image': p} for p in row['images']]
            content.append({'type': 'text', 'text': question})
        messages = [{'role': 'user', 'content': content}]
        if row.get('system') is not None:
            messages.insert(0, {'role': 'system', 'content': row['system']})
        try:
            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images = []
        try:
            for path in row['images']:
                with Image.open(path) as image:
                    images.append(image.convert('RGB'))
            kwargs = {'text': [text], 'return_tensors': 'pt'}
            if images:
                kwargs.update(images=images, images_kwargs={'min_pixels': 4096, 'max_pixels': settings['max_pixels']})
            try:
                encoded = processor(**kwargs)
            except TypeError:
                if 'images_kwargs' not in kwargs:
                    raise
                kwargs.pop('images_kwargs')
                encoded = processor(**kwargs)
        finally:
            for image in images:
                image.close()
    if encoded['input_ids'].shape[1] > settings['max_input_tokens']:
        raise ValueError('input exceeds frozen cap; no silent question/image truncation: ' + row['id'])
    if row['images'] and ('pixel_values' not in encoded or (require_image_grid_thw and 'image_grid_thw' not in encoded)):
        raise ValueError('missing real image tensors; no text-only fallback')
    return dict(encoded)


def append_tokens(inputs, tokens):
    import torch
    result = dict(inputs)
    if 'position_ids' in result or 'cache_position' in result:
        raise ValueError('unexpected explicit position state')
    result['input_ids'] = torch.cat([inputs['input_ids'], tokens], dim=1)
    for key in ('attention_mask', 'mm_token_type_ids', 'token_type_ids'):
        if key in inputs:
            suffix = torch.ones_like(tokens) if key == 'attention_mask' else torch.zeros_like(tokens)
            result[key] = torch.cat([inputs[key], suffix.to(inputs[key].dtype)], dim=1)
    return result
