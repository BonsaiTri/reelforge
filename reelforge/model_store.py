"""Pinned model imports. Only explicit provisioning may use the network."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import shutil
import tempfile
from pathlib import Path

from .config import default_hf_cache, user_data_dir
from .engine.cache_lock import FileLock

REPO = 'istupakov/parakeet-tdt-0.6b-v3-onnx'
REVISION = '14bad591109f9512ad41f964d38c55b3c5d4a67e'
FILES = {
    'config.json': 'eaab520009b972fb278a2ecdadb80661031aac7d14cda8b23b6a89eefe1ddd1c',
    'vocab.txt': 'd58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d',
    'nemo128.onnx': '52a876971ab68a567d3654ae5790234601146ca2808381204e00fdc5b99a3c07',
    'decoder_joint-model.int8.onnx': '4a4a463225c6fb65618ce2d26b4a38e825a372a170b7dcbc1cd23a3e6d6dc5b0',
    'encoder-model.int8.onnx': '9aae7296cc0207f48dab8f983a8a359ec21cf7bdc224d0e70af1a817681cc441',
}


def location(key: str) -> Path:
    if key != 'parakeet':
        raise ValueError('Unknown managed model')
    base = Path(os.getenv('REELFORGE_MODEL_DIR') or user_data_dir() / 'models').expanduser()
    return base / f'{key}-int8-{REVISION}'


def check_directory(root: Path) -> None:
    if root.is_symlink() or root.resolve() != root.parent.resolve() / root.name:
        raise ValueError('Model directory must not be redirected')


def validate(root: Path) -> Path:
    check_directory(root)
    for name, digest in FILES.items():
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f'Missing model file {name}; run model repair')
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                h.update(chunk)
        if h.hexdigest() != digest:
            raise ValueError(f'Checksum mismatch for {name}; run model repair')
    return root


def verify(key: str) -> Path:
    return validate(location(key))


def status() -> dict:
    root = location('parakeet')
    return dict(id='parakeet', name='Parakeet TDT 0.6B v3 · INT8', repo=REPO, revision=REVISION,
                bytes=660163211, installed=all((root / name).is_file() for name in FILES),
                runtime=all(importlib.util.find_spec(m) is not None for m in ('onnx_asr', 'onnxruntime')))


def provision(key: str, *, source: Path | None = None, setup: bool = False) -> Path:
    root = location(key)
    root.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(root.with_suffix('.lock'), timeout=1):
        check_directory(root)
        if source is None:
            try:
                return verify(key)
            except ValueError:
                pass
            from .engine import network

            mode = network.parse_mode_pin(os.getenv(network.MODE_ENV)) if setup else network.current_mode()
            offline = mode not in (None, network.NetworkMode.EXTERNAL)
            from huggingface_hub import snapshot_download

            source = Path(snapshot_download(REPO, revision=REVISION, allow_patterns=list(FILES),
                                            cache_dir=default_hf_cache(), local_files_only=offline))
        with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
            stage = Path(tmp) / 'new'
            stage.mkdir()
            for name in FILES:
                shutil.copyfile(source / name, stage / name)
            validate(stage)
            old = Path(tmp) / 'old'
            if root.exists():
                if any(p.name not in FILES or not p.is_file() for p in root.iterdir()):
                    raise ValueError('Unmanaged files in model directory; refusing replacement')
                root.rename(old)
            try:
                stage.rename(root)
            except OSError:
                if old.exists():
                    old.rename(root)
                raise
        return root


def remove(key: str) -> None:
    root = location(key)
    with FileLock(root.with_suffix('.lock'), timeout=1):
        check_directory(root)
        if root.exists():
            for name in FILES:
                (root / name).unlink(missing_ok=True)
            root.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['status', 'verify', 'install', 'import', 'remove', 'benchmark'])
    parser.add_argument('path', type=Path, nargs='?')
    args = parser.parse_args()
    if args.action in ('import', 'benchmark') and args.path is None:
        parser.error('Provide a local directory for import or 16 kHz mono WAV for benchmark')
    if args.action == 'status':
        print(status())
    elif args.action == 'verify':
        print(verify('parakeet'))
    elif args.action == 'remove':
        remove('parakeet')
    elif args.action == 'benchmark':
        from time import perf_counter

        from .engine.parakeet import Parakeet

        start = perf_counter()
        result = Parakeet().transcribe(args.path)
        elapsed = perf_counter() - start
        print(f'{result.model}: {len(result.words)} words, {result.duration:.2f}s audio in {elapsed:.2f}s '
              f'({result.duration / elapsed:.2f}x real time including load)')
    else:
        print(provision('parakeet', source=args.path if args.action == 'import' else None))


if __name__ == '__main__':
    main()
