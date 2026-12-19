"""Opt-in real inference against provisioned faster-whisper weights.

This denies Python socket/DNS access during inference, not OS-level native
or subprocess traffic. FFmpeg is only used to generate local test speech.
"""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

from reelforge.config import default_hf_cache


@pytest.mark.skipif(
    os.environ.get('REELFORGE_LIVE_OFFLINE_ASR') != '1', reason='requires cached ASR and flite',
)
def test_real_faster_whisper_with_python_network_denied(tmp_path):
    wav = tmp_path / 'spoken.wav'
    subprocess.run([
        'ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
        'flite=text=The quick brown fox jumps over the lazy dog:voice=slt',
        '-ar', '16000', '-ac', '1', '-c:a', 'pcm_s16le', str(wav),
    ], check=True, timeout=30)
    env = dict(os.environ, REELFORGE_NETWORK_MODE='strict-offline',
               REELFORGE_HF_CACHE=str(default_hf_cache()), REELFORGE_ASR_DEVICE='cpu',
               REELFORGE_ASR_COMPUTE='int8')
    script = '''
import sys
from pathlib import Path

def deny(event, args):
    if event in {'socket.connect', 'socket.getaddrinfo', 'socket.gethostbyname', 'socket.sendto'}:
        raise RuntimeError('unexpected network operation: ' + event)

sys.addaudithook(deny)
from reelforge.engine.transcribe import make_backend_for_quality
backend = make_backend_for_quality(model='base', backend_name='faster-whisper')
assert backend.name == 'faster-whisper'
transcript = backend.transcribe(Path(sys.argv[1]), language='en')
text = ' '.join(word.text for word in transcript.words).lower()
assert 'brown fox' in text and 'dog' in text, text
print(text)
'''
    subprocess.run([sys.executable, '-c', script, str(wav)], env=env, check=True, timeout=90)
