"""Model loading and task-vector I/O using the shared parameter selection policy."""
import argparse
import os
import re
import sys
import torch
import torch.nn as nn
from tqdm import tqdm
from transformers import AutoConfig, AutoModel, AutoProcessor
try:
    from transformers import AutoModelForVision2Seq as _AV2S
    _HAS_AV2S = True
except Exception:
    _HAS_AV2S = False
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_EXPERTS_FILE = os.path.join(SCRIPT_DIR, 'tech-expert.txt')
DEFAULT_OUTPUT = os.path.join(SCRIPT_DIR, 'ckpt', 'optmerge_wudi2')
DEFAULT_EXCLUDE_REGEX = ['visual..*', '.*embed_tokens.*', '.*lm_head.*', '.*norm.*', '.*bias.*']

def _find_model_class(path, model_cls_name):
    """Resolve the transformers class named in config.architectures."""
    import transformers
    cls = getattr(transformers, model_cls_name, None)
    if cls is not None:
        return cls
    try:
        __import__(model_cls_name)
        return getattr(transformers, model_cls_name, None)
    except Exception:
        return None

def load_model(path, torch_dtype):
    cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
    archs = list(getattr(cfg, 'architectures', []) or [])
    cls = None
    for name in archs:
        cls = _find_model_class(path, name)
        if cls is not None:
            break
    if cls is not None:
        return cls.from_pretrained(path, torch_dtype=torch_dtype, trust_remote_code=True).eval()
    if _HAS_AV2S:
        from transformers import AutoModelForVision2Seq
        return AutoModelForVision2Seq.from_pretrained(path, torch_dtype=torch_dtype, trust_remote_code=True).eval()
    return AutoModel.from_pretrained(path, torch_dtype=torch_dtype, trust_remote_code=True).eval()

def get_param_names_to_merge(names, exclude_regex):
    out = []
    for n in names:
        if not any((re.match(p, n) for p in exclude_regex)):
            out.append(n)
    return out

class TaskVector:

    def __init__(self, pretrained_model=None, finetuned_model=None, exclude_param_names_regex=None, task_vector_param_dict=None):
        if task_vector_param_dict is not None:
            self.task_vector_param_dict = task_vector_param_dict
        else:
            self.task_vector_param_dict = {}
            pre = dict(pretrained_model.named_parameters())
            fin = dict(finetuned_model.named_parameters())
            from pathlib import Path
            root=str(Path(__file__).resolve().parents[3])
            if root not in sys.path:sys.path.insert(0,root)
            from core.parameter_scope import selected
            names = [n for n,t in pre.items() if selected(n, {'dtype': 'BF16' if t.is_floating_point() else 'I64', 'shape': list(t.shape)})
                     and not any(re.match(p,n) for p in (exclude_param_names_regex or []))]
            with torch.no_grad():
                for n in names:
                    self.task_vector_param_dict[n] = fin[n] - pre[n]

    def combine_with_pretrained_model(self, pretrained_model, scaling_coefficient=1.0):
        pre = dict(pretrained_model.named_parameters())
        with torch.no_grad():
            merged = {}
            for (n, d) in self.task_vector_param_dict.items():
                merged[n] = pre[n] + scaling_coefficient * d
        return merged

def read_experts(path):
    experts = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or ':' not in line:
                continue
            (label, p) = line.split(':', 1)
            p = p.strip()
            if p:
                experts.append((label.strip(), p))
    if len(experts) != 3:
        print(f'WARNING: expected 3 experts in {path}, got {len(experts)}', flush=True)
    return [p for (_, p) in experts]
