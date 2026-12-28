"""Offline Parakeet TDT v3. No native dependencies at import time."""
from __future__ import annotations

import math
import os
import wave
from dataclasses import replace
from pathlib import Path

from .. import model_store
from .interfaces import Transcript, Word
from .transcribe import TranscribeError, get_logger

LANGUAGES = set('bg hr cs da nl en et fi fr de el hu it lv lt mt pl pt ro ru sk sl es sv uk'.split())
PROVIDERS = {'cpu': 'CPUExecutionProvider', 'cuda': 'CUDAExecutionProvider',
             'coreml': 'CoreMLExecutionProvider', 'directml': 'DmlExecutionProvider',
             'openvino': 'OpenVINOExecutionProvider', 'rocm': 'ROCMExecutionProvider',
             'tensorrt': 'TensorrtExecutionProvider', 'migraphx': 'MIGraphXExecutionProvider'}
RATE = 16000
WINDOW = 30
CONTEXT = 2
MODEL = 'parakeet-tdt-v3-int8@' + model_store.REVISION


def load(provider: str):
    try:
        import onnxruntime as ort
        from onnx_asr.manager import Manager
        from onnx_asr.model_specs import create_asr_resolver
    except ImportError as exc:
        raise TranscribeError('Install reelforge[parakeet] with Python 3.11+ or choose Whisper') from exc
    name = PROVIDERS[provider]
    if name not in ort.get_available_providers():
        raise RuntimeError(f'{name} is not installed')
    root = model_store.location('parakeet')
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = min(8, os.cpu_count() or 1)
    if provider == 'directml':
        opts.enable_mem_pattern = False
    with model_store.FileLock(root.with_suffix('.lock'), timeout=5, shared=True):
        model_store.verify('parakeet')
        resolver = create_asr_resolver('nemo-parakeet-tdt-0.6b-v3', local_dir=root, offline=True)
        manager = Manager(onnx_config={'providers': [name], 'sess_options': opts})
        model = manager.create_asr(resolver, quantization='int8').with_timestamps()
    # onnx-asr 0.13.0 exposes the two TDT sessions here. Reject ORT's implicit
    # session downgrade; retry the whole file only through the explicit policy.
    for session in (model.asr._encoder, model.asr._decoder_joint):
        session.disable_fallback()
        if name not in session.get_providers():
            raise RuntimeError(f'{name} failed to initialize')
    return model


def words(result, offset: float, duration: float) -> list[Word]:
    tokens = result.tokens or []
    starts = result.timestamps or []
    ends = result.end_timestamps
    probs = getattr(result, 'logprobs', None)
    if (len(tokens) != len(starts) or (ends is not None and len(ends) != len(tokens))
            or (probs is not None and len(probs) != len(tokens))
            or (not tokens and getattr(result, 'text', '').strip())):
        raise TranscribeError('Incomplete Parakeet token timings')
    groups: list[tuple[str, int, int]] = []
    boundary = True
    for i, token in enumerate(tokens):
        if (not math.isfinite(starts[i]) or not 0 <= starts[i] <= duration + .08
                or (i and starts[i] < starts[i-1])):
            raise TranscribeError('Invalid Parakeet start time')
        if ends is not None and (not math.isfinite(ends[i]) or not starts[i] <= ends[i] <= duration + .08
                                 or (i and ends[i] < ends[i-1])):
            raise TranscribeError('Invalid Parakeet end time')
        token = token.replace('▁', ' ')
        if token.strip():
            if boundary or token[0].isspace():
                groups.append((token.strip(), i, i))
            else:
                text, first, _ = groups[-1]
                groups[-1] = (text + token.strip(), first, i)
        boundary = not token or token[-1].isspace()
    # TDT may emit several word starts without advancing a frame. Divide only
    # that tied span, not the rest of the sentence, and label it as estimated.
    bounds = [starts[first] for _, first, _ in groups] + [duration]
    tied = set()
    i = 0
    while i < len(groups):
        j = i + 1
        while j < len(groups) and bounds[j] == bounds[i]:
            j += 1
        if j > i + 1:
            tied.update(range(i, j))
            step = (bounds[j] - bounds[i]) / (j-i)
            for k in range(i+1, j):
                bounds[k] = bounds[i] + (k-i)*step
        i = j
    out = []
    for j, (text, first, last) in enumerate(groups):
        start, limit = bounds[j:j+2]
        end = ends[last] if ends is not None else None
        measured = j not in tied and end is not None and start < end <= limit
        if limit <= start:
            raise TranscribeError('Overlapping Parakeet word boundaries')
        prob = 1.0
        if probs is not None:
            scores = probs[first:last+1]
            if not all(math.isfinite(p) for p in scores):
                raise TranscribeError('Invalid Parakeet confidence')
            prob = math.exp(min(0, sum(scores)/len(scores)))
        out.append(Word(text, offset+start, offset+(end if measured else limit), prob,
                        'measured' if measured else 'estimated'))
    return out


def stitch(left: list[Word], right: list[Word], seam: float) -> list[Word]:
    """Anchor on a common word near the seam before deciding which decode owns it."""
    matches = []
    for i in range(len(left)-1, -1, -1):
        a = left[i]
        if a.end < seam-CONTEXT:
            break
        for j, b in enumerate(right):
            if b.start > seam+CONTEXT:
                break
            if (a.text.casefold().strip('.,!?') == b.text.casefold().strip('.,!?')
                    and abs(a.start-b.start) < .4 and a.start < b.end and b.start < a.end):
                matches.append((abs(a.start-seam) + abs(b.start-seam), i, j))
    if matches:
        _, i, j = min(matches)
        del left[i+1:]
        right = right[j+1:]
    else:
        while left and (left[-1].start+left[-1].end)/2 >= seam:
            left.pop()
        right = [w for w in right if (w.start+w.end)/2 >= seam]
    for w in right:
        if left and w.start < left[-1].end:
            if w.end <= left[-1].end:
                continue
            w = replace(w, start=left[-1].end, provenance='estimated')
        left.append(w)
    return left


class Parakeet:
    name = 'parakeet'

    def __init__(self, log=None):
        self.log = log or get_logger('parakeet')
        self.provider = os.getenv('REELFORGE_ONNX_PROVIDER', 'cpu').strip().lower()
        if self.provider not in PROVIDERS:
            raise TranscribeError('Unknown ONNX provider; choose ' + ', '.join(PROVIDERS))
        self.fallback = os.getenv('REELFORGE_CPU_FALLBACK', '1').lower() in ('1', 'true', 'yes')
        self.model_id = f'{MODEL}:{self.provider}:fallback={self.fallback}'
        self.check = lambda: None

    def transcribe(self, audio_path: Path, *, language: str | None = None) -> Transcript:
        lang = (language or 'und').lower().replace('_', '-').split('-')[0]
        if lang == 'auto':
            lang = 'und'
        if lang != 'und' and lang not in LANGUAGES:
            raise TranscribeError(f'Parakeet does not support {lang}; select Whisper instead')
        with wave.open(str(audio_path), 'rb') as audio:
            if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (RATE, 1, 2):
                raise TranscribeError('Expected 16 kHz mono signed 16-bit PCM WAV')
            self.check()
            try:
                return self._run(audio, audio_path, lang, self.provider)
            except _ProviderFailure as exc:
                if self.provider == 'cpu' or not self.fallback:
                    raise TranscribeError(str(exc)) from exc
                self.log(f'{self.provider} failed; retrying Parakeet on CPU')
            try:
                return self._run(audio, audio_path, lang, 'cpu')
            except _ProviderFailure as exc:
                raise TranscribeError(str(exc)) from exc

    def _run(self, audio, path, lang, provider):
        try:
            model = load(provider)
        except TranscribeError:
            raise
        except Exception as exc:
            message = f'Parakeet {provider} unavailable. Verify model or select Whisper: {exc}'
            raise _ProviderFailure(message) from exc
        import numpy as np

        total = audio.getnframes()
        items: list[Word] = []
        segments = []
        for pos in range(0, total, WINDOW * RATE):
            self.check()
            left = max(0, pos - CONTEXT * RATE)
            right = min(total, pos + (WINDOW + CONTEXT) * RATE)
            audio.setpos(left)
            samples = np.frombuffer(audio.readframes(right-left), dtype='<i2').astype('float32') / 32768
            if len(samples) != right-left:
                raise TranscribeError('Truncated WAV input')
            try:
                output = model.recognize(samples, sample_rate=RATE)
            except Exception as exc:
                raise _ProviderFailure(f'Parakeet inference failed on {provider}: {exc}') from exc
            self.check()
            chunk = words(output, left/RATE, len(samples)/RATE)
            items = stitch(items, chunk, pos/RATE) if pos else chunk
        for i in range(0, len(items), 32):
            chunk = items[i:i+32]
            segments.append(dict(start=chunk[0].start, end=chunk[-1].end,
                                 text=' '.join(w.text for w in chunk)))
        label = f'{MODEL}:{provider}'
        if provider != self.provider:
            label += f':fallback-from-{self.provider}'
        return Transcript(lang, total/RATE, tuple(items), tuple(segments), path, self.name, label)


class _ProviderFailure(RuntimeError):
    pass
