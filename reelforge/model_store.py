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


SORT_REPO = 'cgus/diar_streaming_sortformer_4spk-v2.1-onnx'
SORT_REVISION = '6418561696a11506e38eb0babd64d7d1081554d5'
SORT_FILE = 'diar_streaming_sortformer_4spk-v2.1.onnx'
SORT_FILES = {SORT_FILE: '82b9c735e1cfc6b36b4ff8a994d9a0573e922d0e80a58a8553b2c58f7aff0c00'}


def manifest(key: str):
    if key == 'parakeet':
        return REPO, REVISION, FILES, 'Parakeet TDT 0.6B v3 · INT8', 660163211
    if key == 'sortformer':
        return SORT_REPO, SORT_REVISION, SORT_FILES, 'Sortformer 4-speaker v2.1 · FP32', 492242946
    raise ValueError('Unknown managed model')


def location(key: str) -> Path:
    _, revision, _, _, _ = manifest(key)
    variant = 'int8' if key == 'parakeet' else 'fp32'
    base = Path(os.getenv('REELFORGE_MODEL_DIR') or user_data_dir() / 'models').expanduser()
    return base / f'{key}-{variant}-{revision}'


def check_directory(root: Path) -> None:
    if root.is_symlink() or root.resolve() != root.parent.resolve() / root.name:
        raise ValueError('Model directory must not be redirected')


def validate(root: Path, key: str = 'parakeet') -> Path:
    check_directory(root)
    for name, digest in manifest(key)[2].items():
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
    return validate(location(key), key)


def status(key: str = 'parakeet') -> dict:
    root = location(key)
    repo, revision, files, title, size = manifest(key)
    return dict(id=key, name=title, repo=repo, revision=revision,
                bytes=size, installed=all((root / name).is_file() for name in files),
                runtime=all(importlib.util.find_spec(m) is not None for m in ('onnx_asr', 'onnxruntime')))


def provision(key: str, *, source: Path | None = None, setup: bool = False) -> Path:
    root = location(key)
    repo, revision, files, _, _ = manifest(key)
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

            source = Path(snapshot_download(repo, revision=revision, allow_patterns=list(files),
                                            cache_dir=default_hf_cache(), local_files_only=offline))
        with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
            stage = Path(tmp) / 'new'
            stage.mkdir()
            for name in files:
                shutil.copyfile(source / name, stage / name)
            validate(stage, key)
            old = Path(tmp) / 'old'
            if root.exists():
                if any(p.name not in files or not p.is_file() for p in root.iterdir()):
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
            for name in manifest(key)[2]:
                (root / name).unlink(missing_ok=True)
            root.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['status', 'verify', 'install', 'import', 'remove', 'benchmark'])
    parser.add_argument('path', type=Path, nargs='?')
    parser.add_argument('--model', choices=['parakeet', 'sortformer'], default='parakeet')
    args = parser.parse_intermixed_args()
    if args.action in ('import', 'benchmark') and args.path is None:
        parser.error('Provide a local directory for import or 16 kHz mono WAV for benchmark')
    if args.action == 'status':
        print(status(args.model))
    elif args.action == 'verify':
        print(verify(args.model))
    elif args.action == 'remove':
        remove(args.model)
    elif args.action == 'benchmark':
        from time import perf_counter

        from .engine.parakeet import Parakeet

        start = perf_counter()
        if args.model == 'sortformer':
            from .engine.sortformer import infer

            turns, provider = infer(args.path)
            seconds = perf_counter()-start
            print(f'{provider}: {len(turns)} turns, {len({t[2] for t in turns})} speakers in {seconds:.2f}s')
            return
        result = Parakeet().transcribe(args.path)
        elapsed = perf_counter() - start
        print(f'{result.model}: {len(result.words)} words, {result.duration:.2f}s audio in {elapsed:.2f}s '
              f'({result.duration / elapsed:.2f}x real time including load)')
    else:
        print(provision(args.model, source=args.path if args.action == 'import' else None))


if __name__ == '__main__':
    main()
