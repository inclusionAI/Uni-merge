"""Checkpoint publication and unconstrained elementwise task-vector coefficients."""
from collections import defaultdict
import json
import os
import shutil

from core.checkpoint_audit.checkpoints import FLOAT_DTYPES


def check_sources(readers):
    base = {k:v for k,v in readers[0].specs.items() if not k.startswith('mtp.')}
    for reader in readers[1:]:
        keys = {k for k in reader.specs if not k.startswith('mtp.')}
        if keys != base.keys():
            raise ValueError(f'{reader.root}: non-MTP checkpoint keys differ')
        for key, ref in base.items():
            spec = reader.specs[key]
            same_type = spec['dtype'] == ref['dtype'] or {spec['dtype'], ref['dtype']} <= FLOAT_DTYPES
            if spec['shape'] != ref['shape'] or not same_type:
                raise ValueError(f'{reader.root}: incompatible tensor {key}')


def mean_checkpoint(readers, output):
    """Accumulate in FP32, use original key/shard layout and Base inference assets."""
    import torch
    from safetensors.torch import save_file
    base = readers[0]
    output.mkdir()
    groups = defaultdict(list)
    for key, filename in base.weight_map.items():
        groups[filename].append(key)
    directory = os.environ.get('PRODISTILL_MEAN_CHECKPOINT_DIR')
    store = None
    if directory:
        from .checkpoint_mean import MeanStore
        store = MeanStore(directory, readers)
    size = 0
    for filename, keys in groups.items():
        if store:
            expected = {key:base.specs[key] for key in keys}
            restored = store.restore(output/filename, expected)
            if restored is not None:
                size += restored
                continue
        from .common import selected
        values = {}
        for key in keys:
            if not selected(key, base.specs[key]):
                value = base.get(key)
            else:
                src = readers[1].get(key)
                total = src.to(dtype=torch.float32, copy=True)
                for expert in readers[2:]:
                    total.add_(expert.get(key))
                value = total.div_(len(readers)-1).to({'F64':torch.float64,'F32':torch.float32,'F16':torch.float16,'BF16':torch.bfloat16}[base.specs[key]['dtype']])
                if not torch.isfinite(value).all():
                    raise ValueError('Nonfinite expert mean: '+key)
            values[key] = value
            size += value.numel()*value.element_size()
        save_file(values, str(output/filename), metadata={'format':'pt'})
        if store:
            store.commit(output/filename, expected)
    for name in base.assets:
        shutil.copy2(base.root/name, output/name)
    index = {'metadata':{'total_size':size}, 'weight_map':base.weight_map}
    (output/'model.safetensors.index.json').write_text(json.dumps(index,indent=2)+'\n')

    if store:
        store.finish(output, base)


def finalize_checkpoint(mean, output, updated):
    """Replace only optimized tensors. Link unchanged temporary shards when possible."""
    import os
    from safetensors.torch import load_file, save_file
    output.mkdir()
    index = json.loads((mean/'model.safetensors.index.json').read_text())
    by_shard = defaultdict(dict)
    for block, path in updated.items():
        from safetensors import safe_open
        with safe_open(str(path), framework='pt') as src:
            for name in src.keys():
                key = block+'.'+name
                by_shard[index['weight_map'][key]][key] = (path,name)
    for file in mean.iterdir():
        dest = output/file.name
        if file.name not in by_shard:
            os.link(file, dest)
            continue
        values = load_file(str(file))
        for key,(path,name) in by_shard[file.name].items():
            with safe_open(str(path), framework='pt') as src:
                values[key] = src.get_tensor(name).to(values[key].dtype)
        save_file(values,str(dest),metadata={'format':'pt'})


class Coefficients:
    """dL/d alpha_e = dL/d W * (W_e - W_base), including vectors and biases."""
    def __init__(self, module, prefix, readers, device, lr):
        import torch
        self.blocks = {}
        self.parameters = []
        for name, weight in module.named_parameters():
            key = prefix+'.'+name
            base = readers[0].get(key).to(device=device,dtype=torch.float32)
            deltas = [r.get(key).to(device=device,dtype=torch.float32).sub_(base) for r in readers[1:]]
            alphas = [torch.nn.Parameter(torch.full_like(base, 1/len(deltas))) for _ in deltas]
            self.blocks[name] = (base,deltas,alphas,weight.dtype)
            self.parameters.extend(alphas)
        self.optimizer = torch.optim.Adam(self.parameters, lr=lr, foreach=False)

    def materialize(self):
        import torch
        with torch.no_grad():
            values = {}
            for name,(base,deltas,alphas,dtype) in self.blocks.items():
                value = base.clone()
                for delta,alpha in zip(deltas,alphas):
                    value.addcmul_(delta,alpha)
                values[name] = value
        return values

    def update(self, values, distributed):
        import torch
        import torch.distributed as dist
        self.optimizer.zero_grad(set_to_none=True)
        finite = torch.ones((),dtype=torch.bool,device=next(iter(values.values())).device)
        for name,(_,deltas,alphas,_) in self.blocks.items():
            grad = values[name].grad
            if grad is None:
                continue
            if distributed:
                dist.all_reduce(grad)
            finite.logical_and_(torch.isfinite(grad).all())
            for delta,alpha in zip(deltas,alphas):
                alpha.grad = grad * delta
        if not finite.item():
            raise FloatingPointError('Nonfinite block gradient')
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
