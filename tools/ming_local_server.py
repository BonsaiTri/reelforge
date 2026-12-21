#!/usr/bin/env python3
"""Standalone local Ming 3.0 TTS sidecar for ReelForge."""

import argparse
import base64
import io
import json
import os
import wave
import sys
import re
import shutil
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

MODEL_ID = "inclusionAI/Ming-3.0-tts-0.5B"
LEGACY_MODEL_ID = "inclusionAI/Ming-omni-tts-0.5B"
MAX_BODY_BYTES = 12 * 1024 * 1024
MAX_TEXT_LEN = 6000
MAX_REF_AUDIO_BYTES = 6 * 1024 * 1024
MAX_REF_DURATION_SEC = 60
MAX_REF_TEXT_LEN = 2000
ALLOWED_HOSTS = {"localhost", "127.0.0.1"}

_engine = None
_sample_rate = 24000


def _parse_args():
    p = argparse.ArgumentParser(description="Local Ming 3.0 TTS sidecar")
    p.add_argument("--upstream", required=True, type=Path, help="Git root containing ming_tts.py")
    p.add_argument("--checkpoint", required=True, type=Path, help="Local checkpoint directory")
    p.add_argument("--port", default=18765, type=int)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--language", default="English")
    p.add_argument("--speaker", choices=("UK_George", "US_Emma"),
                   help="Built-in English speaker for requests without a reference")
    args = p.parse_args()
    if args.port == 0 and os.environ.get('RF_MING_READY') and os.environ.get('RF_MING_SECRET'):
        return args
    if not (1 <= args.port <= 65535):
        p.error("port must be between 1 and 65535")
    return args


def _load_engine(args):
    global _engine, _sample_rate
    upstream = args.upstream.resolve()
    checkpoint = args.checkpoint.resolve()
    if not upstream.is_dir():
        print(f"ERROR: upstream path does not exist: {upstream}", file=sys.stderr)
        sys.exit(1)
    if not (upstream / "ming_tts.py").is_file():
        print(f"ERROR: ming_tts.py not found in {upstream}", file=sys.stderr)
        sys.exit(1)
    if not checkpoint.is_dir():
        print(f"ERROR: checkpoint path does not exist: {checkpoint}", file=sys.stderr)
        sys.exit(1)
    for name in ("config.json", "model.safetensors"):
        if not (checkpoint / name).is_file():
            print(f"ERROR: missing {name} in checkpoint directory", file=sys.stderr)
            sys.exit(1)
    campplus = checkpoint / "campplus.onnx"
    if not campplus.is_file():
        print("ERROR: missing campplus.onnx in checkpoint directory", file=sys.stderr)
        sys.exit(1)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, str(upstream))
    from loguru import logger
    logger.disable("modeling_bailingmm")
    from ming_tts import MingTTS
    engine_type = MingTTS
    if args.device == "cpu":
        import torch

        class CPUMing(MingTTS):
            def _load_prompt(self, paths):
                # Resampling and CAMPPlus run in float32. NumPy/ONNX cannot
                # consume bfloat16 from the surrounding decoder autocast.
                with torch.autocast("cpu", enabled=False):
                    return super()._load_prompt(paths)

        engine_type = CPUMing
    _engine = engine_type(str(checkpoint), device=args.device, text_normalization=False, cache_prompts=False)
    sr = getattr(_engine, "sample_rate", 24000)
    _sample_rate = int(sr) if isinstance(sr, (int, float)) else 24000


def _validate_wav(data: bytes) -> bool:
    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            if wf.getframerate() != _sample_rate:
                return False
            if wf.getnframes() <= 0:
                return False
        return True
    except Exception:
        return False


class Handler(BaseHTTPRequestHandler):
    language = "English"
    speaker = None

    def setup(self, *args, **kwargs):
        super().setup(*args, **kwargs)
        self.request.settimeout(10)

    def log_message(self, fmt, *a):
        pass

    def _check_host(self) -> bool:
        hosts = self.headers.get_all('Host', [])
        if len(hosts) != 1:
            return False
        port = self.server.server_address[1]
        return hosts[0] in (f'127.0.0.1:{port}', f'localhost:{port}')

    def _reject_origin(self) -> bool:
        return self.headers.get("Origin") is not None

    def _send_json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_error(self, code, msg):
        self._send_json(code, {"error": msg})

    def do_GET(self):
        if not self._check_host():
            self._send_error(403, "Forbidden")
            return
        if self._reject_origin():
            self._send_error(403, "Origin header rejected")
            return
        if self.path == "/health":
            self._send_json(200, {
                "status": "ok",
                "model": MODEL_ID,
                "speaker": self.speaker,
                "sample_rate": _sample_rate,
            })
        elif self.path == "/v1/models":
            self._send_json(200, {"data": [{"id": MODEL_ID}]})
        else:
            self._send_error(404, "Not found")

    def do_POST(self):
        import secrets
        secret = os.environ.get('RF_MING_SECRET')
        if secret and not secrets.compare_digest(self.headers.get('Authorization', '').encode(),
                                                 ('Bearer ' + secret).encode()):
            self._send_error(403, 'Private speech worker')
            return
        if not self._check_host():
            self._send_error(403, "Forbidden")
            return
        if self._reject_origin():
            self._send_error(403, "Origin header rejected")
            return
        ct = self.headers.get("Content-Type", "")
        if ct.split(";")[0].strip() != "application/json":
            self._send_error(415, "Content-Type must be application/json")
            return
        if self.headers.get("Transfer-Encoding"):
            self._send_error(400, "Transfer-Encoding not supported")
            return
        cl = self.headers.get("Content-Length")
        if cl is None:
            self._send_error(400, "Missing Content-Length")
            return
        try:
            body_len = int(cl)
        except ValueError:
            self._send_error(400, "Invalid Content-Length")
            return
        if body_len <= 0:
            self._send_error(400, "Invalid body size")
            return
        if body_len > MAX_BODY_BYTES:
            # Drain (capped) so the client is not aborted mid-send.
            remaining = min(body_len, 64 * 1024 * 1024)
            while remaining > 0:
                chunk = self.rfile.read(min(remaining, 65536))
                if not chunk:
                    break
                remaining -= len(chunk)
            self._send_error(400, "Invalid body size")
            return
        raw = self.rfile.read(body_len)
        if len(raw) != body_len:
            self._send_error(400, "Incomplete body")
            return
        try:
            decoded = raw.decode("utf-8")
        except UnicodeDecodeError:
            self._send_error(400, "Invalid UTF-8")
            return
        if any((ord(c) < 32 and c not in "\t\n\r") or 0xD800 <= ord(c) <= 0xDFFF for c in decoded):
            self._send_error(400, "Invalid characters in request body")
            return
        try:
            payload = json.loads(decoded)
        except json.JSONDecodeError:
            self._send_error(400, "Invalid JSON")
            return
        if not isinstance(payload, dict):
            self._send_error(400, "Body must be a JSON object")
            return
        if payload.get("stream", False) is not False:
            self._send_error(400, "Only non-streaming supported")
            return
        if self.path != "/v1/audio/speech":
            self._send_error(404, "Not found")
            return
        text = payload.get("input", "")
        if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT_LEN:
            self._send_error(400, f"input must be non-empty string <= {MAX_TEXT_LEN} chars")
            return
        fmt = payload.get("response_format", "wav")
        if fmt != "wav":
            self._send_error(400, "Only wav format supported")
            return
        model = payload.get("model", MODEL_ID)
        if model not in (MODEL_ID, LEGACY_MODEL_ID):
            self._send_error(400, "Unsupported model")
            return
        voice = payload.get("voice", "default")
        if voice != "default":
            self._send_error(400, "Only default voice supported")
            return
        if "instructions" in payload:
            self._send_error(400, "Unsupported field: instructions")
            return
        ref_audio_b64 = payload.get("ref_audio")
        ref_text = payload.get("ref_text")
        ref_wav_path = None
        tmp_dir = None
        if ref_audio_b64 is not None:
            if not isinstance(ref_audio_b64, str):
                self._send_error(400, "ref_audio must be a base64-encoded string")
                return
            try:
                ref_bytes = base64.b64decode(ref_audio_b64)
            except Exception:
                self._send_error(400, "ref_audio is not valid base64")
                return
            if len(ref_bytes) > MAX_REF_AUDIO_BYTES:
                self._send_error(400, "ref_audio exceeds 6 MB limit")
                return
            try:
                with wave.open(io.BytesIO(ref_bytes), "rb") as wf:
                    nframes = wf.getnframes()
                    frate = wf.getframerate()
            except Exception:
                self._send_error(400, "ref_audio is not a valid WAV file")
                return
            if frate <= 0 or nframes / frate > MAX_REF_DURATION_SEC:
                self._send_error(400, f"ref_audio exceeds {MAX_REF_DURATION_SEC} second limit")
                return
        if ref_text is not None:
            if not isinstance(ref_text, str) or len(ref_text) > MAX_REF_TEXT_LEN:
                self._send_error(400, "ref_text must be a string <= 2000 chars")
                return
        if not re.search(r"[^\W_]", text):
            self._send_error(400, "input has no speakable content")
            return
        try:
            if ref_audio_b64 is not None:
                tmp_dir = tempfile.mkdtemp()
                ref_wav_path = os.path.join(tmp_dir, "ref.wav")
                with open(ref_wav_path, "wb") as f:
                    f.write(ref_bytes)
                audio_bytes = self._synthesize(text, prompt_wav_path=ref_wav_path, prompt_text=ref_text)
            else:
                audio_bytes = self._synthesize(text)
        except Exception as exc:
            print(f"ERROR: synthesis failed ({type(exc).__name__})", file=sys.stderr)
            self._send_error(500, "Synthesis failed")
            return
        finally:
            if tmp_dir is not None:
                shutil.rmtree(tmp_dir, ignore_errors=True)
        if not _validate_wav(audio_bytes):
            self._send_error(500, "Invalid WAV output")
            return
        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(audio_bytes)))
        self.end_headers()
        self.wfile.write(audio_bytes)

    def _synthesize(self, text: str, prompt_wav_path=None, prompt_text=None) -> bytes:
        # Upstream uses CUDA-only autocast around float32 speaker features.
        if getattr(_engine, 'device', None) == 'cpu':
            import torch
            with torch.autocast('cpu', dtype=torch.bfloat16):
                return self._generate(text, prompt_wav_path, prompt_text)
        return self._generate(text, prompt_wav_path, prompt_text)

    def _generate(self, text, prompt_wav_path, prompt_text):
        import soundfile as sf
        if prompt_wav_path is not None:
            waveform = _engine.synthesize(
                task="TTS",
                text=text,
                language_id=self.language,
                prompt_wav_path=prompt_wav_path,
                prompt_text=prompt_text,
                use_spk_emb=True,
                use_zero_spk_emb=False,
            )
        elif self.speaker:
            waveform = _engine.synthesize(task="IP", text=text,
                                          controls={"ip": self.speaker},
                                          use_zero_spk_emb=True)
        else:
            waveform = _engine.synthesize(
                task="TTS",
                text=text,
                language_id=self.language,
                use_zero_spk_emb=True,
            )
        buf = io.BytesIO()
        sf.write(buf, waveform.detach().float().cpu().numpy().reshape(-1), _sample_rate, subtype="PCM_16", format="WAV")
        return buf.getvalue()


def main():
    args = _parse_args()
    _load_engine(args)
    Handler.language = args.language
    Handler.speaker = args.speaker
    server = HTTPServer(("127.0.0.1", args.port), Handler)
    if args.port == 0:
        ready = Path(os.environ['RF_MING_READY'])
        tmp = ready.with_suffix('.tmp')
        tmp.write_text(str(server.server_port), encoding='ascii')
        tmp.replace(ready)
    print(f"Ming TTS sidecar listening on 127.0.0.1:{server.server_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
