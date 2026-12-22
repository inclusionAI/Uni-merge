"""Persist and restore each complete shard of the six-expert mean independently."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from core.checkpoint_audit.checkpoints import header
from .checkpoint_blocks import blob, digest


def write_verified(path, content):
    if path.exists() and path.read_bytes() == content:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.partial-', delete=False) as f:
        f.write(content)
    tmp = Path(f.name)
    try:
        if tmp.read_bytes() != content:
            raise IOError(f'Failed to read back {tmp}')
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def checkpoint_inputs(readers):
    sources = []
    for r in readers:
        shards = {}
        for name in sorted(set(r.weight_map.values())):
            st = (r.root / name).stat()
            shards[name] = [st.st_size, st.st_mtime_ns]
        sources.append(dict(root=str(r.root), index=hashlib.sha256(blob(r.weight_map)).hexdigest(),
                            config=digest(r.root / 'config.json'), shards=shards))
    return dict(version=1, policy='equal FP32 expert mean; base MTP and nonfloat', ordered_sources=sources)


class MeanStore:
    def __init__(self, directory, readers):
        self.root = Path(directory)
        self.receipts = self.root / '.receipts'
        self.receipts.mkdir(exist_ok=True, parents=True)
        manifest = self.receipts / 'sources.json'
        identity = blob(checkpoint_inputs(readers))
        self.key = hashlib.sha256(identity).hexdigest()
        if manifest.exists() and manifest.read_bytes() != identity:
            raise ValueError(f'Initial mean uses different sources: {manifest}')
        write_verified(manifest, identity)
        cache = os.environ.get('PRODISTILL_MEAN_LOCAL_CACHE')
        self.cache = Path(cache) / self.key if cache else None
        if self.cache:
            self.cache.mkdir(parents=True, exist_ok=True)

    def validate(self, path, expected):
        actual = header(path)
        if actual.keys() != expected.keys() or any(
            a['dtype'] != expected[k]['dtype'] or a['shape'] != expected[k]['shape'] for k,a in actual.items()
        ):
            raise ValueError(f'Unexpected initial mean tensor layout: {path}')
        return sum(a['data_offsets'][1] - a['data_offsets'][0] for a in actual.values())

    def remember(self, path):
        if self.cache:
            dst = self.cache / path.name
            if not dst.exists():
                try:
                    os.link(path, dst)
                except OSError:
                    pass  # The durable copy is sufficient for recovery.

    def restore(self, dest, expected):
        marker = self.receipts / (dest.name + '.json')
        if not marker.exists():
            return None
        receipt = json.loads(marker.read_bytes())
        remote = self.root / dest.name
        if (receipt['run'] != self.key or receipt['name'] != dest.name or
                remote.stat().st_size != receipt['bytes']):
            raise ValueError(f'Invalid initial mean receipt: {marker}')
        cache = self.cache / dest.name if self.cache else None
        if cache and cache.exists() and cache.stat().st_size == receipt['bytes'] and digest(cache) == receipt['sha256']:
            try:
                os.link(cache, dest)
            except OSError:
                shutil.copyfile(cache, dest)
        else:
            shutil.copyfile(remote, dest)
            if digest(dest) != receipt['sha256']:
                raise IOError(f'Corrupt initial mean: {remote}')
            self.remember(dest)
        tensor_bytes = self.validate(dest, expected)
        if receipt['tensor_bytes'] != tensor_bytes:
            raise ValueError(f'Invalid tensor byte count: {marker}')
        print('prodistill_mean_shard_restored', dest.name, flush=True)
        return tensor_bytes

    def commit(self, path, expected):
        tensor_bytes = self.validate(path, expected)
        checksum = digest(path)
        dest = self.root / path.name
        if not dest.exists() or dest.stat().st_size != path.stat().st_size or digest(dest) != checksum:
            with tempfile.NamedTemporaryFile(dir=self.root, prefix='.partial-', delete=False) as f:
                tmp = Path(f.name)
            try:
                shutil.copyfile(path, tmp)
                if tmp.stat().st_size != path.stat().st_size or digest(tmp) != checksum:
                    raise IOError(f'Initial mean copy failed readback: {tmp}')
                tmp.replace(dest)
            finally:
                tmp.unlink(missing_ok=True)
        receipt = dict(name=path.name, run=self.key, bytes=path.stat().st_size,
                       tensor_bytes=tensor_bytes, sha256=checksum)
        write_verified(self.receipts / (path.name + '.json'), blob(receipt))
        self.remember(path)
        print('prodistill_mean_shard_saved', path.name, flush=True)

    def finish(self, output, base):
        for name in [*base.assets, 'model.safetensors.index.json']:
            write_verified(self.root / name, (output / name).read_bytes())
        names = sorted(set(base.weight_map.values()))
        receipts = [json.loads((self.receipts / (n + '.json')).read_bytes()) for n in names]
        write_verified(self.receipts / 'COMPLETE.json', blob(dict(run=self.key, shards=receipts)))
