"""Exercise kernel cache locks with independent Python interpreters."""
from __future__ import annotations

import os
import subprocess
import sys
import time

import pytest

from reelforge.engine.cache import Cache, CacheError

_OWNER = """
import sys, time
from pathlib import Path
from reelforge.engine.cache import Cache
c = Cache(sys.argv[1])
p = Path(sys.argv[2])
with c.lock('producer'):
    tmp = c._unique_tmp(p / 'render.mp4')
    tmp.write_bytes(b'partial')
    print(tmp.name, flush=True)
    time.sleep(60)
"""
_READER = """
import sys
from reelforge.engine.cache import Cache
with Cache(sys.argv[1]).activity():
    print('ready', flush=True)
    input()
"""


def test_live_producer_reader_and_eviction(tmp_path):
    cache = Cache(tmp_path, max_bytes=1)
    entry = cache.dir_for('test-render', {'input': 'fixture'})
    with subprocess.Popen([sys.executable, '-c', _OWNER, str(cache.root), str(entry)],
                          stdout=subprocess.PIPE, text=True) as owner:
        try:
            tmp_name = owner.stdout.readline().strip()
            assert tmp_name
            temp = entry / tmp_name
            old = time.time() - 3600
            os.utime(temp, (old, old))
            for lock in (cache.root / '.locks').glob('*.lock'):
                os.utime(lock, (old, old))
            with pytest.raises(CacheError, match='cache lock timeout'):
                with cache.lock('producer', timeout=0.1):
                    pytest.fail('a second producer acquired an actively held lock')
            assert cache.cleanup_temps() == 0 and temp.exists()
            with subprocess.Popen([sys.executable, '-c', _READER, str(cache.root)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as reader:
                try:
                    assert reader.stdout.readline().strip() == 'ready'
                    assert not cache.cleanup()['reclaimable_entries']
                    owner.kill()
                    owner.wait(timeout=10)
                    with cache.lock('producer', timeout=3):
                        assert cache.cleanup_temps() == 1 and not temp.exists()
                    assert not cache.cleanup()['reclaimable_entries'] and entry.exists()
                finally:
                    reader.communicate(input='done\n', timeout=10)
            result = cache.cleanup()
            assert result['reclaimable_entries'] == [entry.name], result
            assert not entry.exists()
        finally:
            if owner.poll() is None:
                owner.kill()
                owner.wait(timeout=10)


def test_large_committed_file_detects_same_size_corruption(tmp_path):
    cache = Cache(tmp_path)
    entry = cache.dir_for('large', {})
    artifact = entry / 'render.mp4'
    with artifact.open('wb') as stream:
        stream.truncate(65 * (1 << 20))
    outputs = {artifact.name: artifact}
    cache.complete_stage(entry, stage='large', outputs=outputs)
    assert cache.stage_complete(entry, outputs)
    with artifact.open('r+b') as stream:
        stream.seek(-1, os.SEEK_END)
        stream.write(b'x')
    assert not cache.stage_complete(entry, outputs)
