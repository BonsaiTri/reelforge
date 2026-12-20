"""Sub-30 ms forced alignment (plan rev-18 §2.2, stage 2 ASR refinement).

Voxtral-Mini-4B emits word boundaries on its 12.5 Hz token cadence, i.e. in
~80 ms steps. Kinetic "word-slam" captions (`--subtitle-engine hyperframes`,
`--asr-quality high`) need 10–20 ms precision, so the transcript from stage 1
is re-timed here against a Wav2Vec2 CTC acoustic model.

Two properties matter more than the model choice:

* **Never fake precision.** If the aligner, its weights or torchaudio are
  unavailable, the words come back untouched and `report["aligned"]` is
  False. A word is only re-timed when the aligner actually saw audio.
* **Import-safe.** `torch` / `transformers` are imported inside the aligner's
  load path, so `--help`, `probe` and `render` stay lightweight.

The CTC Viterbi decoder below is dependency-free (pure Python over the
emission ids), which also makes the alignment logic testable offline with
injected posteriors.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from .interfaces import Word

#: Default acoustic model for the refinement pass.
DEFAULT_ALIGNMENT_MODEL = "facebook/wav2vec2-base-960h"

#: A refinement pass must land inside this window to count as "sub-30 ms".
TARGET_PRECISION_MS = 30.0

#: CTC vocabulary is letters + apostrophe + blank; anything else is dropped.
_WORD_CHARS = re.compile(r"[^a-z']+")


class AlignmentError(RuntimeError):
    """The refinement pass could not run (missing deps, bad audio)."""


def precision_ms(words: Sequence[Word]) -> float:
    """Empirical timing resolution: the median distance between distinct
    word boundaries. ~80 ms for raw Voxtral tokens, ~10-20 ms after
    alignment. Used by the pipeline/tests to prove refinement happened.

    A single word has a start and an end, so its resolution is its duration —
    that is the only boundary spacing the transcript actually exposes.
    """
    boundaries = sorted({round(w.start, 4) for w in words} | {round(w.end, 4) for w in words})
    if len(boundaries) < 2:
        return float("inf")
    gaps = sorted(b - a for a, b in zip(boundaries, boundaries[1:], strict=False)
                  if b - a > 1e-6)
    if not gaps:
        return float("inf")
    mid = len(gaps) // 2
    median = gaps[mid] if len(gaps) % 2 else (gaps[mid - 1] + gaps[mid]) / 2
    return round(median * 1000.0, 3)


def _clean(text: str) -> str:
    return _WORD_CHARS.sub("", text.lower().replace("’", "'"))


def ctc_viterbi(
    emissions: Sequence[int],
    targets: Sequence[int],
    *,
    blank: int = 0,
) -> list[int] | None:
    """Align a target token sequence to frame-wise emission ids.

    `emissions[t]` is the arg-max CTC token at frame `t`; `targets` are the
    non-blank target tokens. Returns one frame index per target token (the
    frame where that token was emitted) or None if the paths do not match.

    This is the classic CTC forced-alignment DP restricted to arg-max
    emissions: O(T·L) with L = len(targets).
    """
    T = len(emissions)
    if T == 0 or not targets:
        return None

    # Collapse repeats exactly like CTC decoding does (a b b a -> a b a).
    ext: list[int] = [blank]
    for tok in targets:
        ext.extend((tok, blank))
    L = len(ext)

    # This is a *cost* DP: 0 frames match, 1 frame mismatches, and we minimise.
    within = math.inf
    dp = [within] * L
    dp[0] = 0.0
    if L > 1:
        dp[1] = 0.0

    back: list[list[int]] = []
    for t in range(T):
        e = emissions[t]
        new = [within] * L
        ptr = [0] * L
        for s in range(L):
            best, best_from = within, s
            for cand in (s, s - 1, s - 2):
                if cand < 0 or dp[cand] == within:
                    continue
                if cand == s - 2 and ext[s] == blank:
                    continue
                if cand == s - 2 and ext[s - 1] == ext[s]:
                    continue
                if dp[cand] < best:  # lower cost wins (minimisation)
                    best, best_from = dp[cand], cand
            if best == within:
                continue
            cost = 0.0 if ext[s] == e else 1.0
            new[s] = best + cost
            ptr[s] = best_from
        dp = new
        back.append(ptr)

    # Ending on the trailing blank is fine (and normal); prefer whichever of
    # the last two states is cheaper. Preferring L-1 unconditionally rejected
    # every well-aligned path, because a transcript ending on a token leaves
    # the final blank unreachable within T frames.
    end = None
    for cand in (L - 1, L - 2):
        if cand >= 0 and dp[cand] != within:
            if end is None or dp[cand] < dp[end]:
                end = cand
    if end is None:
        return None

    # Walk back to frame 0. State s is a token state iff s is odd, and it then
    # corresponds to targets[s // 2]. A token may occupy several consecutive
    # frames (CTC permits staying), so collect every frame per token and pick
    # that token's onset. Taking one frame per *visited state* instead — the
    # obvious implementation — silently drops tokens whenever the DP jumps a
    # state, which is common on noisy arg-max emissions, and then every
    # alignment looks degenerate.
    visited: dict[int, list[int]] = {}
    s = end
    for t in range(T - 1, -1, -1):
        if s % 2 == 1:
            visited.setdefault(s // 2, []).append(t)
        s = back[t][s]

    onsets: dict[int, int] = {}
    for idx, frames in visited.items():
        frames.sort()
        # The DP may pass through a token state on frames whose arg-max is
        # something else (it is a global path through a noisy sequence). The
        # onset is the first frame where that token was actually emitted;
        # only if the token never fires do we fall back to the path entry.
        emitted = [t for t in frames if emissions[t] == targets[idx]]
        onsets[idx] = emitted[0] if emitted else frames[0]

    if len(onsets) != len(targets):
        # The arg-max path does not cover every target token: the transcript
        # and the audio disagree (bad audio, wrong language, hallucinated
        # words). Refuse rather than invent a boundary.
        return None
    return [onsets[i] for i in range(len(targets))]


@dataclass
class AlignmentReport:
    aligned: bool
    model: str = ""
    precision_ms: float = 0.0
    reason: str = ""
    frames: int = 0

    def as_dict(self) -> dict:
        return {
            "aligned": self.aligned,
            "model": self.model,
            # `json.dumps` writes float("inf") as bare `Infinity`, which is not
            # valid JSON and breaks strict consumers (browsers, jq, FastAPI
            # clients). "unknown" is the honest representation.
            "precision_ms": (
                self.precision_ms if math.isfinite(self.precision_ms) else None
            ),
            "reason": self.reason,
            "frames": self.frames,
        }


class Wav2Vec2Aligner:
    """CTC forced aligner over a 16 kHz mono WAV (lazy model load)."""

    name = "wav2vec2"
    frame_seconds = 0.02  # wav2vec2-base: 20 ms output stride

    def __init__(
        self,
        model_id: str = DEFAULT_ALIGNMENT_MODEL,
        *,
        device: str | None = None,
        hf_cache: str | Path | None = None,
        local_only: bool = False,
        log=None,
    ) -> None:
        self.local_only = local_only
        self.model_id = model_id
        self.device = device
        self.hf_cache = hf_cache
        self.log = log
        self._model = None
        self._processor = None
        self._vocab: dict[str, int] = {}

    # -- availability -----------------------------------------------------
    @staticmethod
    def available() -> tuple[bool, str]:
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError as exc:
            return False, f"alignment dependencies missing ({exc.name}); pip install reelforge[asr]"
        return True, ""

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        # RF-19: the alignment weights download from the HF hub on first use.
        from .. import config as _config
        from . import network

        # When no explicit cache is given, use the same cache the rest of the
        # pipeline uses (REELFORGE_HF_CACHE / ~/.cache/huggingface/hub) so the
        # provisioned check and the download destination always agree.
        cache = Path(self.hf_cache) if self.hf_cache is not None else _config.default_hf_cache()
        mode = network.current_mode()
        if network.gate_blocks(mode, network.hf_model_provisioned(self.model_id, cache)):
            raise AlignmentError(network.provisioning_remediation(
                f"alignment model {self.model_id}", cache,
                f"provision it while online (e.g. `hf download {self.model_id} "
                f"--cache-dir {cache})`)"))
        from transformers import AutoProcessor, Wav2Vec2ForCTC

        kwargs = {"cache_dir": str(cache)}
        if self.local_only:
            kwargs['local_files_only'] = True
        self._processor = AutoProcessor.from_pretrained(self.model_id, **kwargs)
        self._model = Wav2Vec2ForCTC.from_pretrained(self.model_id, **kwargs)
        if self.device:
            self._model = self._model.to(self.device)
        self._model.eval()
        self._vocab = self._build_vocab()
        if self.log:
            self.log(f"alignment model loaded: {self.model_id} "
                     f"({len(self._vocab)} alignment tokens)")

    def _build_vocab(self) -> dict[str, int]:
        """char -> CTC token id from the loaded processor's vocabulary.

        wav2vec2-base-960h's 32-class CTC space is *uppercase*: E=5, T=6,
        ... Z=31, apostrophe=27, word boundary '|'=4, blank=0 — not
        a=1..z=26. The old ASCII positional heuristic therefore never
        matched real emissions and the "refined" timings were silently
        left at their ASR estimates. Building the map from the tokenizer's
        vocabulary (and storing both cases) is what makes forced
        alignment actually precise; chars absent from the model vocab stay
        absent so those words keep their ASR timing instead of faking a
        refinement.
        """
        tok = getattr(self._processor, "tokenizer", self._processor)
        vocab: dict[str, int] = {}
        get_vocab = getattr(tok, "get_vocab", None)
        if callable(get_vocab):
            try:
                vocab = {str(k): int(v) for k, v in get_vocab().items()}
            except Exception:
                vocab = {}
        if not vocab:
            t2i = getattr(tok, "token2id", None)
            if isinstance(t2i, dict):
                vocab = {str(k): int(v) for k, v in t2i.items()}
        if not vocab:
            i2t = getattr(tok, "id2token", None)
            if isinstance(i2t, dict):
                vocab = {str(ch): int(tid) for tid, ch in i2t.items()}
        mapping: dict[str, int] = {}
        for ch, tid in vocab.items():
            if len(ch) != 1:
                continue
            mapping.setdefault(ch, tid)
            mapping.setdefault(ch.upper(), tid)
            mapping.setdefault(ch.lower(), tid)
        return mapping

    # -- posteriors -------------------------------------------------------
    def emissions(
        self,
        audio_path: str | Path,
        *,
        chunk_seconds: float = 30.0,
        overlap_seconds: float = 2.0,
    ) -> tuple[list[int], float]:
        """Arg-max CTC token id per 20 ms frame, plus the frame duration.

        The audio is processed in overlapping chunks (default 30 s with 2 s
        overlap). Running the encoder over a whole long recording at once
        allocates multi-gigabyte attention intermediates (a ~26 min clip OOM'd
        at ~5 GB on CPU); chunking keeps peak memory bounded to one window
        while producing the same per-frame arg-max sequence on the 20 ms
        frame grid. The global frame count per chunk is measured from the
        model output itself (the feature extractor's boundary padding is not
        exactly linear), and chunks are stitched by trimming each chunk's
        leading frames back to the running timeline, so the global frame
        index `k` still corresponds to ~`k * frame_seconds` of audio.
        """
        self._ensure_loaded()
        import soundfile as sf
        import torch

        samples, rate = sf.read(str(audio_path), dtype="float32", always_2d=False)
        if rate != 16000:
            raise AlignmentError(f"alignment needs 16 kHz mono WAV, got {rate} Hz")
        total = int(samples.shape[-1])
        if total <= 0:
            return [], self.frame_seconds

        chunk_len = max(int(chunk_seconds * rate), int(overlap_seconds * rate) + rate)
        step = max(chunk_len - int(overlap_seconds * rate), 1)

        global_ids: list[int] = []
        fps: float | None = None
        for start in range(0, total, step):
            end = min(total, start + chunk_len)
            seg = samples[start:end]
            inputs = self._processor(seg, sampling_rate=rate, return_tensors="pt")
            inputs = {k: v for k, v in inputs.items() if torch.is_tensor(v)}
            if self.device:
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.inference_mode():
                logits = self._model(**inputs).logits
            ids = logits.argmax(dim=-1)[0].tolist()
            if not ids:
                continue
            if fps is None:
                # Measured, not assumed: the feature extractor's window/hop
                # boundary math is not exactly linear in sample count.
                fps = len(ids) * rate / (end - start)
                global_ids.extend(ids)
                continue
            # Where should this chunk's first frame sit on the global grid?
            expected_start = int(round(start / rate * fps))
            skip = expected_start - len(global_ids)
            skip = max(0, min(skip, len(ids) - 1))
            global_ids.extend(ids[skip:])
            if self.log:
                frac = end / total
                self.log(f"alignment chunk {frac:.0%} done")
        if not global_ids:
            return [], self.frame_seconds
        # Recompute the effective frame duration from the measured rate so the
        # word-window math in align_with_emissions matches the real grid.
        frame_seconds = (total / rate) / len(global_ids)
        return global_ids, frame_seconds

    # -- align ------------------------------------------------------------
    def align(
        self,
        audio_path: str | Path,
        words: Sequence[Word],
        *,
        language: str | None = None,
    ) -> tuple[list[Word], AlignmentReport]:
        frame_ids, frame_seconds = self.emissions(audio_path)
        # `__getitem__` raises KeyError for characters outside the model's
        # single-letter vocab; `align_with_emissions` treats that as "unmatched"
        # and keeps the original timing (no invented precision).
        return align_with_emissions(
            words, frame_ids, frame_seconds, model=self.model_id,
            vocabulary=self._vocab.__getitem__,
        )


def align_with_emissions(
    words: Sequence[Word],
    frame_ids: Sequence[int],
    frame_seconds: float,
    *,
    model: str = "injected",
    vocabulary: Callable[[str], int] | None = None,
    pad: float = 0.35,
) -> tuple[list[Word], AlignmentReport]:
    """Core refinement step: map a character-level CTC path back onto words.

    `vocabulary` maps a character to its CTC token id (default: alphabetical
    ASCII heuristic for tests). Words whose characters cannot be matched keep
    their original timings — again: no invented precision.

    Each word is aligned inside a window of `+-pad` seconds around its ASR
    estimate, so the pass stays linear in the length of the recording and
    cannot reorder words.
    """
    if not words:
        return list(words), AlignmentReport(False, model, 0.0, "no words")
    if not frame_ids:
        return list(words), AlignmentReport(False, model, 0.0, "no emissions")

    if vocabulary is None:
        def vocabulary(ch: str) -> int:  # a=1..z=26, '=27, space=0
            if ch == " ":
                return 0
            if ch == "'":
                return 27
            return ord(ch) - ord("a") + 1

    cache: dict[str, int] = {}

    def tok(ch: str) -> int | None:
        if ch in cache:
            return cache[ch]
        try:
            value = vocabulary(ch)
        except KeyError:
            return None
        cache[ch] = value
        return value

    refined: list[Word] = []
    matched = 0
    for w in words:
        chars = [c for c in _clean(w.text) if tok(c) is not None]
        if not chars:
            refined.append(w)
            continue
        targets = [tok(c) for c in chars]

        # Search only the neighbourhood the ASR put this word in. Aligning each
        # word against the *whole* recording is what the naive version did: the
        # DP happily matched a word's first occurrence anywhere, so repeated
        # words both landed at 0.0 s, later words could precede earlier ones,
        # and the cost was O(words x frames x letters) — minutes of CPU on a
        # long recording. The ASR timings are already roughly right; the
        # refinement only needs a local window.
        lo = max(0, int(round((w.start - pad) / frame_seconds)))
        hi = min(len(frame_ids), int(round((w.end + pad) / frame_seconds)) + 1)
        if hi - lo < len(targets):
            hi = min(len(frame_ids), lo + max(len(targets), 2))
        span = frame_ids[lo:hi]

        path = ctc_viterbi(span, targets)
        if path is None:
            refined.append(w)
            continue
        start = (lo + path[0]) * frame_seconds
        end = (lo + path[-1] + 1) * frame_seconds
        # A "refined" word that ends before it starts, or that is absurdly
        # long, is worse than the original estimate: keep what we had.
        if not (start <= end) or (end - start) > max(2.0, 6.0 * (w.end - w.start)):
            refined.append(w)
            continue
        refined.append(replace(w, start=round(start, 4), end=round(end, 4), provenance="aligned"))
        matched += 1

    report = AlignmentReport(
        aligned=matched > 0,
        model=model,
        precision_ms=precision_ms(refined),
        frames=len(frame_ids),
        reason="" if matched else "no word could be matched to the acoustic path",
    )
    return refined, report


def refine_words(
    words: Sequence[Word],
    audio_path: str | Path | None,
    *,
    aligner=None,
    enabled: bool = True,
    log=None,
) -> tuple[list[Word], AlignmentReport]:
    """Run the stage-2 refinement pass, degrading gracefully.

    Returns the (possibly) re-timed words plus a report that the caller stores
    in the transcript/manifest, so a fallback is always visible downstream.
    """
    if not enabled:
        return list(words), AlignmentReport(False, reason="alignment disabled")
    if not words:
        return list(words), AlignmentReport(False, reason="empty transcript")
    if audio_path is None:
        return list(words), AlignmentReport(False, reason="no normalized audio")

    if aligner is None:
        ok, why = Wav2Vec2Aligner.available()
        if not ok:
            if log:
                log(f"alignment skipped: {why}")
            return list(words), AlignmentReport(False, reason=why)
        aligner = Wav2Vec2Aligner(log=log)

    try:
        return aligner.align(Path(audio_path), list(words))
    except AlignmentError as exc:
        if log:
            log(f"alignment failed: {exc}")
        return list(words), AlignmentReport(False, reason=str(exc))
    except Exception as exc:  # missing weights, OOM, bad audio — never fatal
        if log:
            log(f"alignment failed: {type(exc).__name__}: {exc}")
        return list(words), AlignmentReport(False, reason=f"{type(exc).__name__}: {exc}")
