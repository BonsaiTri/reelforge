"""Local NVIDIA Streaming Sortformer 4spk v2.1, via the pinned ONNX export.

The graph scores 80 ms frames. Speaker channels are file-local, not names or
voiceprints. Keep one file's context in memory only; never share it across jobs.
"""
from __future__ import annotations

import os
import wave
from pathlib import Path

from .. import model_store
from .cache_lock import FileLock

RATE = 16000
FRAME = 1280
STEP = FRAME / RATE
WINDOW = 188
CONTEXT = 1
HISTORY = 188


def _policy():
    provider = os.getenv('REELFORGE_SORTFORMER_PROVIDER', 'cpu').strip().lower()
    fallback = os.getenv('REELFORGE_CPU_FALLBACK', '1').lower() in ('1', 'true', 'yes')
    return provider, fallback


def identity() -> str:
    provider, fallback = _policy()
    return f'sortformer-v2.1:{model_store.SORT_REVISION}:{provider}:fallback={fallback}:3'


def segments(scores, duration):
    """Hysteresis applied per speaker: allow overlap, never bridge silent gaps."""
    import numpy as np

    if (scores.ndim != 2 or scores.shape[1] != 4 or not np.isfinite(scores).all()
            or (scores < 0).any() or (scores > 1).any()):
        raise ValueError('Invalid Sortformer probabilities')
    turns = []
    for speaker, column in enumerate(scores.T):
        start = None
        for i, value in enumerate(np.append(column, 0)):
            if start is None and value >= .55:
                start = i
            elif start is not None and value < .4:
                end = min(i*STEP, duration)
                if end - start*STEP >= .15:
                    turns.append((start*STEP, end, f'SPEAKER_{speaker:02}'))
                start = None
    labels = {}
    ordered = []
    for start, end, channel in sorted(turns):
        label = labels.setdefault(channel, f'SPEAKER_{len(labels):02}')
        ordered.append((start, end, label))
    return ordered


def match_channels(previous, decoded):
    """Match channels on re-scored speaker memory, not on utterance order alone."""
    from itertools import permutations

    import numpy as np

    if not len(previous):
        return decoded
    history = decoded[:len(previous)]
    speech = (previous.max(axis=1) >= .55) & (history.max(axis=1) >= .55)
    shared = previous[speech].T @ history[speech]
    # Four speakers: evaluate all 24 assignments. Prefer identity on ties.
    def score(order):
        return sum(shared[i, j] for i, j in enumerate(order)), sum(i == j for i,j in enumerate(order))

    order = max(permutations(range(4)), key=score)
    return np.ascontiguousarray(decoded[:, order])


def _history(embeddings, scores):
    """Keep stable first-voice anchors in time order, plus a moving recent tail."""
    import numpy as np

    if len(scores) <= HISTORY:
        return embeddings, scores
    selected = []
    recent = 36
    per_speaker = (HISTORY-recent)//4
    for channel in range(4):
        own = scores[:-recent, channel]
        other = np.delete(scores[:-recent], channel, axis=1).max(axis=1)
        eligible = np.flatnonzero((own > .6) & (other < .35))
        selected.extend(eligible[:per_speaker])
    selected.sort()
    selected.extend(range(len(scores)-recent, len(scores)))
    return embeddings[:, selected, :].copy(), scores[selected].copy()


def stream(path: Path, session, features):
    """Bound acoustic features and speaker memory independently of file length."""
    import numpy as np

    history = np.empty((1, 0, 512), dtype=np.float32)
    empty = history
    previous = np.empty((0, 4), dtype=np.float32)
    outputs = ['spkcache_fifo_chunk_preds', 'chunk_pre_encode_embs']
    results = []
    with wave.open(str(path), 'rb') as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (RATE, 1, 2):
            raise ValueError('Sortformer expects a 16 kHz mono PCM16 WAV')
        length = audio.getnframes()
        if not length:
            return []
        for pos in range(0, length, WINDOW*FRAME):
            left = CONTEXT if pos else 0
            start = pos - left*FRAME
            stop = min(length, pos + (WINDOW+CONTEXT)*FRAME)
            audio.setpos(start)
            samples = np.frombuffer(audio.readframes(stop-start), dtype='<i2').astype('float32') / 32768
            if samples.size != stop-start:
                raise ValueError('Truncated Sortformer audio input')
            frames = (samples.size + FRAME-1)//FRAME
            padded = np.pad(samples, (0, frames*FRAME-samples.size))[None, :]
            mel, _ = features(padded, np.array([padded.size], dtype=np.int64))
            chunk = np.ascontiguousarray(mel[:, :, :frames*8].transpose(0, 2, 1))
            inputs = {'chunk': chunk, 'spkcache': history, 'fifo': empty}
            feed = {**inputs, **{k+'_lengths': np.array([v.shape[1]], dtype=np.int64)
                                for k,v in inputs.items()}}
            posterior, embeddings = session.run(outputs, feed)
            prior = history.shape[1]
            if (posterior.shape != (1, prior+frames, 4) or embeddings.shape != (1, frames, 512)
                    or not np.isfinite(embeddings).all() or not np.isfinite(posterior).all()):
                raise ValueError('Malformed Sortformer output')
            count = min(WINDOW, frames-left)
            aligned = match_channels(previous, posterior[0])
            current = aligned[prior+left:prior+left+count].copy()
            results.append(current)
            history, previous = _history(
                np.concatenate((history, embeddings[:,left:left+count]), axis=1),
                np.concatenate((previous, current)))
    return segments(np.concatenate(results), length/RATE)


def infer(path: Path):
    from .parakeet import PROVIDERS

    provider, fallback = _policy()
    if provider not in PROVIDERS:
        raise ValueError('Unknown Sortformer provider: ' + provider)
    try:
        return _infer(path, provider), provider
    except (ValueError, OSError, ImportError, wave.Error):
        raise
    except Exception:
        if not fallback or provider == 'cpu':
            raise
    return _infer(path, 'cpu'), f'cpu:fallback-from-{provider}'


def _infer(path: Path, provider: str):
    import onnxruntime as ort
    from onnx_asr.preprocessors.numpy_preprocessor import NemoPreprocessorNumpy

    from .parakeet import PROVIDERS

    name = PROVIDERS[provider]
    if name not in ort.get_available_providers():
        raise RuntimeError(f'{name} not installed')
    root = model_store.location('sortformer')
    options = ort.SessionOptions()
    if provider == 'directml':
        options.enable_mem_pattern = False
    options.intra_op_num_threads = min(8, os.cpu_count() or 1)
    with FileLock(root.with_suffix('.lock'), timeout=5, shared=True):
        model_store.verify('sortformer')
        session = ort.InferenceSession(str(root / model_store.SORT_FILE), sess_options=options,
                                       providers=[name])
        session.disable_fallback()
        if name not in session.get_providers():
            raise RuntimeError(f'{name} failed to initialize')
    # This export requires unnormalized 128-bin log-mels, unlike Parakeet ASR.
    return stream(path, session, NemoPreprocessorNumpy('nemo128_vad'))
