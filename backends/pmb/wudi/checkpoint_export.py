"""Export canonical live-model keys without Transformers legacy reverse renaming."""
import json
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file, _remove_duplicate_names
from huggingface_hub import split_torch_state_dict_into_shards

def save_canonical(model, processor, output):
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    if list(root.glob('*.safetensors')):
        raise ValueError('Refusing to overwrite existing weights')
    state = {key: value for key, value in model.state_dict().items() if not key.startswith('mtp.')}
    if any(k.startswith('model.language_model.visual.') for k in state):
        raise ValueError('Malformed visual namespace before export')
    # Tied embeddings (e.g. Qwen3.5 lm_head <-> input embeddings) share
    # storage and safetensors rejects duplicated aliases. Preserve the input
    # embedding key because that is the canonical key present in the Base
    # checkpoint, and record the dropped alias in safetensors metadata.
    # Prefer the language-model input-embedding key because it is the key
    # stored by the Base checkpoint; state_dict() values are detached views,
    # so identity comparison against embedding.weight is not reliable.
    preferred_names = [k for k in state if k.endswith('embed_tokens.weight')]
    metadata = {'format': 'pt'}
    for kept_name, dropped in _remove_duplicate_names(state, preferred_names=preferred_names).items():
        for name in dropped:
            metadata.setdefault(name, kept_name)
            del state[name]
    expected = {k: list(v.shape) for k, v in state.items()}
    for k, v in state.items():
        if not torch.isfinite(v).all():
            raise ValueError(f'Non-finite merged tensor: {k}')
    split = split_torch_state_dict_into_shards(state, max_shard_size='10GB')
    for filename, keys in split.filename_to_tensors.items():
        save_file({k: state[k].detach().cpu().contiguous() for k in keys}, str(root / filename), metadata=metadata)
    if split.is_sharded:
        (root/'model.safetensors.index.json').write_text(json.dumps({'metadata': split.metadata, 'weight_map': split.tensor_to_filename}, indent=2))
    model.config.save_pretrained(root)
    if getattr(model, 'generation_config', None) is not None:
        model.generation_config.save_pretrained(root)
    processor.save_pretrained(root)
    actual = {}
    for filename in split.filename_to_tensors:
        with safe_open(str(root/filename), framework='pt') as f:
            for k in f.keys():
                if k in actual or split.tensor_to_filename[k] != filename:
                    raise ValueError(f'Duplicate or misindexed tensor: {k}')
                actual[k] = f.get_slice(k).get_shape()
    if actual != expected:
        raise ValueError('Exported names/shapes differ from live merged model')
    (root/'export_verified.json').write_text(json.dumps({'tensor_count':len(actual),'shards':len(split.filename_to_tensors),'canonical_names':True,'finite':True},indent=2))
    print(f'Export verified: {len(actual)} tensors, {len(split.filename_to_tensors)} shards',flush=True)
