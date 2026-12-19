"""Windows SAPI voice synthesis via PowerShell."""

import os
import subprocess
import tempfile
import wave
from pathlib import Path

from .tts import TtsError


class WindowsVoiceSynthesizer:
    """Synthesize speech using the built-in Windows SAPI engine."""

    def synthesize(self, text: str, out: Path, *, cancel_event=None) -> Path:
        """Synthesize one text block; raises TtsError on any failure.

        ``cancel_event`` is checked before starting (SAPI itself is not
        interruptible mid-sentence, but a cancelled job must not queue new
        work — RF-14 pt 5).
        """
        if cancel_event is not None and cancel_event.is_set():
            raise TtsError("TTS request cancelled")
        if os.name != "nt":
            raise TtsError("Windows-only synthesis")
        if not text or not text.strip():
            raise TtsError("Text must be non-blank")

        sysroot = os.environ.get("SystemRoot", r"C:\Windows")
        ps_exe = Path(sysroot) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
        if not ps_exe.is_absolute():
            raise TtsError("PowerShell path must be absolute")

        try:
            out = Path(out).resolve()
        except OSError:
            raise TtsError("Cannot resolve output path") from None

        ps_code = (
            "$ErrorActionPreference='Stop';"
            "Add-Type -AssemblyName System.Speech;"
            "$reader=[System.IO.StreamReader]::new([Console]::OpenStandardInput(),"
            " [System.Text.Encoding]::UTF8);"
            "$text=$reader.ReadToEnd();"
            "$reader.Dispose();"
            "$speech=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
            "try {"
            " $speech.SetOutputToWaveFile($env:REELFORGE_WAV_OUT);"
            " $speech.Speak($text)"
            "} finally {"
            " $speech.Dispose()"
            "}"
        )

        try:
            with tempfile.TemporaryDirectory(dir=out.parent) as tmpdir:
                wav_path = Path(tmpdir) / "output.wav"
                env = os.environ.copy()
                env["REELFORGE_WAV_OUT"] = str(wav_path)
                try:
                    proc = subprocess.run(
                        [str(ps_exe), "-NoProfile", "-NonInteractive", "-Command", ps_code],
                        input=text.encode("utf-8"),
                        env=env,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=120,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                except subprocess.TimeoutExpired:
                    raise TtsError("Synthesis timed out") from None
                except OSError:
                    raise TtsError("Process error") from None

                if proc.returncode != 0:
                    raise TtsError("Synthesis process failed")

                if not wav_path.exists():
                    raise TtsError("No WAV output produced")

                try:
                    with wave.open(str(wav_path), "rb") as wf:
                        if wf.getframerate() <= 0 or wf.getnframes() <= 0:
                            raise TtsError("Invalid WAV data")
                        if not wf.readframes(1):
                            raise TtsError("Cannot read WAV frames")
                except (wave.Error, EOFError, OSError):
                    raise TtsError("Invalid WAV output") from None

                try:
                    os.replace(str(wav_path), str(out))
                except OSError:
                    raise TtsError("Cannot place output file") from None

                return out
        except TtsError:
            raise
        except OSError:
            raise TtsError("Temporary directory error") from None
