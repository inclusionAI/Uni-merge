"""One immutable readback-verified checkpoint per completed ProDistill block."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time


def digest(path):
    with path.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def blob(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + '\n').encode()


def identity(cfg, selection, names, readers, world):
    sources = {}
    for reader in readers:
        files = {}
        for filename in sorted(set(reader.weight_map.values())):
            stat = (reader.root / filename).stat()
            files[filename] = [stat.st_size, stat.st_mtime_ns]
        sources[str(reader.root)] = {'shards': files, 'index': hashlib.sha256(blob(reader.weight_map)).hexdigest(),
                                   'config': digest(reader.root / 'config.json')}
    code = Path(__file__).parent
    return {'version': 1, 'config': cfg, 'world_size': world, 'blocks': names,
            'source_checkpoints': sources,
            'calibration': {r: [v['sha256'], v['source_lines']] for r, v in selection.items()},
            'code': {n: digest(code / n) for n in ('prodistill.py','prodistill_weights.py','adapter.py','data.py')}}


class BlockStore:
    def __init__(self, root, signature):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.key = hashlib.sha256(blob(signature)).hexdigest()
        self.names = signature['blocks']
        manifest = self.root / 'run.json'
        if not manifest.exists():
            with tempfile.NamedTemporaryFile(dir=self.root, prefix='.run-', delete=False) as tmp:
                tmp.write(blob(signature))
            part = Path(tmp.name)
            if part.read_bytes() != blob(signature):
                raise IOError('ProDistill resume manifest failed readback')
            part.rename(manifest)
        if manifest.read_bytes() != blob(signature):
            raise ValueError(f'Incompatible inputs or settings for resume directory {self.root}')

    def directory(self, index):
        return self.root / f'{index:03d}-{self.names[index]}'

    def restore(self, state):
        prefix = []
        for index, name in enumerate(self.names):
            folder = self.directory(index)
            if not folder.exists():
                break
            meta = json.loads((folder / 'complete.json').read_bytes())
            if (meta['run'] != self.key or meta['index'] != index or meta['metrics']['block'] != name
                    or meta['file'] != 'weights.safetensors'):
                raise ValueError(f'Invalid ProDistill block receipt: {folder}')
            local = state / (name + '.safetensors')
            shutil.copyfile(folder / meta['file'], local)
            if local.stat().st_size != meta['bytes'] or digest(local) != meta['sha256']:
                raise IOError(f'Corrupt ProDistill checkpoint: {folder}')
            prefix.append(meta['metrics'])
        return prefix

    def commit(self, index, path, metrics):
        final = self.directory(index)
        checksum = digest(path)
        meta = {'run': self.key, 'index': index, 'file': 'weights.safetensors',
                'sha256': checksum, 'bytes': path.stat().st_size, 'metrics': metrics}
        for attempt in range(3):
            try:
                if not final.exists():
                    stage = Path(tempfile.mkdtemp(dir=self.root, prefix=f'.{index:03d}-'))
                    dest = stage / meta['file']
                    shutil.copyfile(path, dest)
                    if dest.stat().st_size != meta['bytes'] or digest(dest) != checksum:
                        raise IOError(f'Weight readback failed: {dest}')
                    receipt = stage / 'complete.json'
                    receipt.write_bytes(blob(meta))
                    if receipt.read_bytes() != blob(meta):
                        raise IOError(f'Receipt readback failed: {receipt}')
                    stage.rename(final)
                if (final / 'complete.json').read_bytes() != blob(meta):
                    raise ValueError(f'Conflicting ProDistill block receipt: {final}')
                return
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
