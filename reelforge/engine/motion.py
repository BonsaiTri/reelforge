"""Motion-graphics engine: prompt -> script -> HyperFrames composition -> video.

Complements `hyperframes.py` (the ASS caption-burn engine): that one overlays
captions on existing footage; this one generates a full-frame motion-graphics
film from scratch.

Pipeline order (mirrors `pipeline.run_motion`):

1. An LLM turns a one-line prompt into a scene script
   (narration text + on-screen headline + scene kind).
2. Ming TTS narrates each scene (voice cloning via a reference clip).
3. Scene durations are set from the *measured* narration length, then a
   deterministic HyperFrames composition is written from the script, so the
   film ends exactly when the voice ends.
4. `npx hyperframes render` renders the composition to MP4, and ffmpeg mixes
   the per-scene WAVs at their timeline offsets and muxes the narration in.

The composition builder deliberately emits a small fixed set of templates
(headline / sub with GSAP entrances) instead of free-form HTML:
prompt-injected text must never become executable markup, and renders must
stay reproducible. All injected text is HTML-escaped.
"""

from __future__ import annotations

import hashlib
import html
import json
import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from .ffmpeg import ffmpeg

TAIL_SECONDS = 0.6      # breathing room after each scene's narration
OUTRO_TAIL_SECONDS = 1.2  # the last scene holds a beat longer
DEFAULT_CHARS_PER_SEC = 16.0  # used for duration *estimates* (dry run)

ASPECT_SIZES = {
    "9:16": (1080, 1920),
    "16:9": (1920, 1080),
    "1:1": (1080, 1080),
    "4:5": (1080, 1350),
    "4:3": (1280, 960),
}

SCENE_KINDS = ("title", "beat", "outro")

PALETTES: dict[str, dict] = {
    "ink": {
        "ground": "#0a0a0f", "ink": "#f5f5f7",
        "accents": ["#6ee7ff", "#a78bfa", "#f472b6", "#34d399", "#fbbf24", "#f87171"],
    },
    "ember": {
        "ground": "#160a05", "ink": "#fff3ea",
        "accents": ["#ff8a3c", "#ffb25e", "#ff5e5b", "#ffd97d", "#ff7ab8"],
    },
    "teal": {
        "ground": "#04141a", "ink": "#eafcff",
        "accents": ["#2dd4bf", "#38bdf8", "#a5f3fc", "#34d399", "#818cf8"],
    },
    "paper": {
        "ground": "#f6f1e7", "ink": "#1a1712",
        "accents": ["#c2452d", "#1f6f5c", "#b98a1c", "#31479b", "#7a2f8f"],
    },
    "violet": {
        "ground": "#120818", "ink": "#f4ecff",
        "accents": ["#a78bfa", "#f0abfc", "#818cf8", "#e879f9", "#67e8f9"],
    },
}


class MotionError(RuntimeError):
    """A motion stage failed (script, TTS, hyperframes render, audio mix, mux)."""


# ---------------------------------------------------------------------------
# Script
# ---------------------------------------------------------------------------

@dataclass
class MotionScene:
    text: str           # narration line (what the voice says)
    visual: str         # short on-screen headline (a few words)
    kind: str = "beat"  # title | beat | outro
    duration: float = 0.0  # set after TTS measurement (audio + tail)


@dataclass
class MotionScript:
    title: str
    scenes: list = field(default_factory=list)  # MotionScene

    @property
    def total_seconds(self) -> float:
        return sum(s.duration for s in self.scenes)

    def offsets(self) -> list[float]:
        """Timeline start of each scene (sum of preceding durations)."""
        out, acc = [], 0.0
        for s in self.scenes:
            out.append(acc)
            acc += s.duration
        return out

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "scenes": [
                {"text": s.text, "visual": s.visual, "kind": s.kind,
                 "duration": round(s.duration, 3)}
                for s in self.scenes
            ],
        }


def _normalize_script(obj, *, assembled: bool = False) -> MotionScript:
    """Validate an LLM reply and return a MotionScript.

    Raises ValueError on a schema violation — `LLM.json` re-asks with the
    error attached on the next attempt.
    """
    if not isinstance(obj, dict):
        raise ValueError("expected a JSON object")
    title = str(obj.get("title") or "").strip()
    if not (3 <= len(title) <= 90):
        raise ValueError(f"title must be 3-90 chars, got {len(title)}")
    raw_scenes = obj.get("scenes")
    if not isinstance(raw_scenes, list) or len(raw_scenes) < 3 or (not assembled and len(raw_scenes) > 12):
        got = len(raw_scenes) if isinstance(raw_scenes, list) else type(raw_scenes).__name__
        raise ValueError(f"scenes must be a list of 3-12 entries, got {got}")
    scenes: list[MotionScene] = []
    for i, sc in enumerate(raw_scenes):
        if not isinstance(sc, dict):
            raise ValueError(f"scene {i + 1} must be an object")
        text = str(sc.get("text") or "").strip()
        visual = str(sc.get("visual") or sc.get("headline") or "").strip() or text[:40]
        kind = str(sc.get("kind") or "beat").strip().lower()
        if kind not in SCENE_KINDS:
            kind = "beat"
        if not (8 <= len(text) <= 400):
            raise ValueError(f"scene {i + 1} narration must be 8-400 chars, got {len(text)}")
        scenes.append(MotionScene(text=text, visual=visual[:80], kind=kind))
    # A film always opens with a title card and closes with an outro: the
    # model is told to, but this keeps the template honest either way.
    scenes[0].kind = "title"
    scenes[-1].kind = "outro"
    return MotionScript(title=title, scenes=scenes)


_SCRIPT_SYSTEM = (
    "You are a motion-graphics director writing the script for a short "
    "full-screen animated film (no live footage: kinetic type, color fields, "
    "simple geometric motion). "
    "Return ONLY a JSON object with exactly this shape:\n"
    '{"title": "short punchy film title (5-12 words)",\n'
    ' "scenes": [{"text": "one narration sentence for this scene '
    '           (brief phrase or sentence fitting the narration budget)",\n'
    '             "visual": "the on-screen headline for this scene (2-6 words)",\n'
    '             "kind": "title" | "beat" | "outro"}]}\n'
    "Rules: the first scene has kind \"title\" (its visual is the film title), "
    "the last scene has kind \"outro\", everything between is \"beat\". "
    "Kinds are internal metadata only. Never put scene numbers, intro/outro labels, "
    "or section headings in the film title, visuals, or narration. "
    "The narration must read as one continuous voice-over when the scenes are "
    "played in order — no scene numbers, no stage directions, no markdown. "
    "Match the tone the prompt asks for; keep every sentence short enough to "
    "be spoken in a few seconds."
)


def generate_script(prompt: str, llm, target_seconds: float = 30.0, *, theme: str = "", progress=None) -> MotionScript:
    """Use bounded model calls, with a single opening and conclusion for the film."""
    if not math.isfinite(target_seconds) or target_seconds < 5:
        raise ValueError("target must be a finite number of at least 5 seconds")
    if target_seconds <= 180:
        return _write_segment(prompt, llm, target_seconds, theme=theme)

    count = math.ceil(target_seconds / 75)
    seconds = target_seconds / count
    film = MotionScript(title="")
    elapsed = 0.0
    for i in range(count):
        # Correct pacing drift gradually, without skipping the closing section.
        remaining = (target_seconds - elapsed) / (count - i)
        budget = min(seconds * 1.25, max(seconds * 0.5, remaining))
        if progress:
            progress(f"Writing section {i + 1}/{count} · {budget:.0f}s")
        context = json.dumps([s.text for s in film.scenes[-2:]], ensure_ascii=False)
        covered = json.dumps([s.visual for s in film.scenes[-24:]], ensure_ascii=False)
        segment = _write_segment(
            prompt, llm, budget,
            f"Write ONLY section {i + 1} of {count} of one continuous {target_seconds:g}-second film. "
            "Introduce the subject only in section 1. Develop a new point or example here, without "
            "repeating previous material. Conclude only in the final section. Do not announce sections. "
            f"Do not cover the entire topic in this section. Aim for {round(budget * 2.2)} spoken words. "
            f"Film title: {film.title}. Recently covered: {covered}. Prior narration: {context}.",
            theme=theme,
        )
        if not i:
            film.title = segment.title
        for scene in segment.scenes:
            scene.kind = "beat"
            elapsed += len(scene.text) / DEFAULT_CHARS_PER_SEC + TAIL_SECONDS
        film.scenes.extend(segment.scenes)
    film.scenes[0].kind = "title"
    film.scenes[-1].kind = "outro"
    return film


def _write_segment(prompt, llm, target_seconds, direction="", *, theme="") -> MotionScript:
    n = max(3, min(12, int(round(target_seconds / 4))))
    tail = (n - 1) * TAIL_SECONDS + OUTRO_TAIL_SECONDS
    char_budget = max(8 * n, round((target_seconds - tail) * DEFAULT_CHARS_PER_SEC))
    user = (
        f"Prompt: {prompt.strip()}\n"
        f"Target length: about {target_seconds:.0f} seconds, so use exactly {n} scenes. "
        f"Aim for a total narration of roughly {char_budget} characters across all scenes "
        f"excluding scene holds. "
        f"For clips under ten seconds use only a short phrase for each scene. {direction}"
    )
    if theme and theme.strip():
        user += (
            f" Theme and design direction: {theme.strip()} "
            "Match the tone, imagery, and visual design of the theme throughout. "
            "Do not name the theme itself or describe the design in the narration."
        )
    obj = llm.json(
        [
            {"role": "system", "content": _SCRIPT_SYSTEM},
            {"role": "user", "content": user},
        ],
        validate=_normalize_script,
        attempts=3,
        temperature=0.7,
    )
    return obj


MAX_SCRIPT_CHARS = 6000
MAX_TTS_CHUNK = 400


def _speakable_lines(text: str) -> list[str]:
    """Drop markup/code lines that must never be narrated aloud.

    Keeps prose (including flag explanations like '-d runs it detached...').
    Drops: fenced code blocks (``` ... ```, including ```bash), bare language
    headers ('Bash', 'Shell:', ...), '[Visual]:' stage directions, shell
    command lines (first token a known command, or a '$ ' prompt), and
    flag-only lines ('--name my-web', '-p 8080:80'). A leading 'Title: '
    prefix is stripped and the remainder kept as prose. A line wrapped in
    double quotes has the outer quotes removed. Unbalanced fences swallow
    the rest of the input (treated as code).
    """
    import re as _re
    _commands = {
        "docker", "docker-compose", "git", "curl", "wget", "npm", "pip",
        "pip3", "python", "python3", "node", "npx", "brew", "apt", "apt-get",
        "yarn", "pnpm", "kubectl", "helm", "aws", "az", "gcloud", "ssh",
        "scp", "rsync", "cd", "ls", "pwd", "mkdir", "rm", "cp", "mv", "cat",
        "echo", "export", "source", "chmod", "kill", "ps", "killall",
        "systemctl", "service", "df", "du", "top", "htop", "grep", "sed",
        "awk", "find", "tar", "zip", "unzip", "lsb_release", "which", "env",
    }
    _languages = {"bash", "shell", "terminal", "python", "javascript",
                  "typescript", "json", "yaml", "yml", "code", "sh", "zsh"}
    out: list[str] = []
    in_fence = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = _re.match(r"(?i)^title:\s*(.+)$", line)
        if m:
            # Title remainder is prose (e.g. 'Docker in 5 Minutes'); bypass
            # the command/language filters below.
            out.append(m.group(1).strip())
            continue
        if _re.match(r"(?i)^\[visual\]", line):
            continue
        if _re.fullmatch(r"(?i)[a-z][a-z0-9]*:?", line) and line.rstrip(":").lower() in _languages:
            continue
        if line.startswith("$ "):
            continue
        first = line.split(None, 1)[0].lower()
        if first in _commands or (
            first.startswith("sudo") and len(line.split()) > 1
            and line.split()[1].lower() in _commands
        ):
            continue
        if _re.fullmatch(r"--?[a-zA-Z][\w-]*(\s+\S+)?", line):
            continue
        if len(line) > 1 and line.startswith('"') and line.endswith('"'):
            line = line[1:-1].strip()
        if line:
            out.append(line)
    return out

def script_from_text(text: str) -> MotionScript:
    """Build a MotionScript from raw narration text.

    Splits on sentence boundaries and newlines, then greedily chunks to
    MAX_TTS_CHUNK characters. First scene is title, last is outro (if multi).
    Raises ValueError with fixed messages; never echoes input text.
    """
    import re

    if not isinstance(text, str):
        raise ValueError("text must be a string")
    if len(text) > MAX_SCRIPT_CHARS:
        raise ValueError(f"text exceeds {MAX_SCRIPT_CHARS} characters")
    if not any(c.isalnum() for c in text):
        raise ValueError("text must contain at least one alphanumeric character")

    chunks: list[str] = []
    all_tokens: list[str] = []
    current: list[str] = []
    current_len = 0

    def _flush():
        nonlocal current, current_len
        if current:
            chunks.append(" ".join(current))
            current = []
            current_len = 0

    for line in _speakable_lines(text):
        stripped = line.strip()
        if not stripped:
            continue
        for piece in re.split(r'(?<=[.!?…])\s+', stripped):
            for word in piece.split():
                if len(word) > MAX_TTS_CHUNK:
                    raise ValueError(f"token exceeds {MAX_TTS_CHUNK} characters")
                all_tokens.append(word)
                space = 1 if current else 0
                if current and current_len + space + len(word) > MAX_TTS_CHUNK:
                    _flush()
                current.append(word)
                current_len += (1 if len(current) > 1 else 0) + len(word)
            if current_len >= 100:
                _flush()
        _flush()

    if not all_tokens:
        raise ValueError("text contains no words")
    # Merge short chunks to cut per-call TTS overhead: two adjacent
    # chunks both under 120 chars combine when the result stays within
    # MAX_TTS_CHUNK. Long chunks (the visual focus of their scene) are
    # never merged, either side.
    merged: list[str] = []
    for chunk in chunks:
        if (merged and len(merged[-1]) < 120 and len(chunk) < 120
                and len(merged[-1]) + 1 + len(chunk) <= MAX_TTS_CHUNK):
            merged[-1] = merged[-1] + " " + chunk
        else:
            merged.append(chunk)
    chunks = merged
    if len(chunks) > 80:
        raise ValueError("too many scenes (maximum 80)")

    scenes: list[MotionScene] = []
    n = len(chunks)
    for i, chunk in enumerate(chunks):
        words = chunk.split()
        visual = " ".join(words[:5])
        if len(visual) > 42:
            visual = visual[:42].rsplit(" ", 1)[0] if " " in visual[:42] else visual[:42]
        kind = "title" if i == 0 else ("outro" if i == n - 1 and n > 1 else "beat")
        scenes.append(MotionScene(text=chunk, visual=visual, kind=kind))

    title_words = all_tokens[:5]
    title = " ".join(title_words)
    if len(title) > 42:
        title = title[:42].rsplit(" ", 1)[0] if " " in title[:42] else title[:42]

    return MotionScript(title=title, scenes=scenes)


# ---------------------------------------------------------------------------
# Composition builder (deterministic templates, all text escaped)
# ---------------------------------------------------------------------------

def _hex_rgba(value: str, alpha: float) -> str:
    value = value.lstrip("#")
    r, g, b = (int(value[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r}, {g}, {b}, {alpha:.2f})"


# Keyword hints for inferring a palette from a prompt or explicit theme when
# the caller did not pick a style. Deterministic and offline: no model call.
_PALETTE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "ember": ("fire", "flame", "sunset", "desert", "volcano", "warm", "ember", "heat", "sunrise"),
    "teal": ("ocean", "sea", "teal", "mint", "ice", "glacier", "reef", "tide", "river", "water"),
    "paper": ("vintage", "paper", "editorial", "retro", "light", "cream", "journal", "print", "hand"),
    "violet": ("galaxy", "neon", "cosmic", "space", "purple", "violet", "night sky", "star"),
    "ink": ("night", "dark", "moody", "noir", "midnight", "shadow", "storm", "ink"),
}


def pick_palette(style: str | None, seed: str, theme: str = "") -> str:
    """Resolve a palette key.

    An explicit style wins. Otherwise score the theme plus the seed (prompt or
    title) against keyword hints; the best match wins, and ties (or no match)
    fall back to a deterministic hash of seed + theme.
    """
    if style and style in PALETTES:
        return style
    haystack = f"{theme} {seed}".lower()
    best: str | None = None
    best_score = 0
    for key, words in _PALETTE_KEYWORDS.items():
        score = sum(1 for word in words if word in haystack)
        if score > best_score:
            best, best_score = key, score
    if best is not None:
        return best
    keys = sorted(PALETTES)
    return keys[int(hashlib.sha256(f"{seed}|{theme}".encode("utf-8")).hexdigest(), 16) % len(keys)]


def _scene_background(i: int, accent: str) -> str:
    """CSS background for scene i — four rotating deterministic patterns."""
    a = accent
    glow = _hex_rgba(a, 0.28)
    slab = _hex_rgba(a, 0.20)
    line = _hex_rgba(a, 0.10)
    which = i % 4
    if which == 0:  # corner glow
        return (
            f"radial-gradient(62% 52% at 26% 20%, {glow} 0%, transparent 62%), "
            f"radial-gradient(40% 34% at 82% 88%, {_hex_rgba(a, 0.14)} 0%, transparent 60%)"
        )
    if which == 1:  # diagonal slab
        return (
            f"linear-gradient(115deg, transparent 40%, {slab} 40%, {slab} 58%, transparent 58%), "
            f"radial-gradient(50% 44% at 74% 30%, {_hex_rgba(a, 0.16)} 0%, transparent 62%)"
        )
    if which == 2:  # grid + center glow
        return (
            f"repeating-linear-gradient(0deg, {line} 0 2px, transparent 2px 96px), "
            f"repeating-linear-gradient(90deg, {line} 0 2px, transparent 2px 96px), "
            f"radial-gradient(58% 48% at 50% 46%, {glow} 0%, transparent 66%)"
        )
    return (  # which == 3: ring
        f"radial-gradient(circle at 70% 62%, transparent 33%, {_hex_rgba(a, 0.30)} 34%, transparent 37%), "
        f"radial-gradient(60% 50% at 28% 24%, {_hex_rgba(a, 0.16)} 0%, transparent 60%)"
    )


def composition_html(
    script: MotionScript,
    width: int,
    height: int,
    *,
    palette_key: str,
    fps: int = 30,
) -> str:
    """Emit the HyperFrames `index.html` for the script.

    Scene windows come from `MotionScene.duration` (set from measured TTS
    audio by the pipeline), so the composition's total duration matches the
    narration track exactly.
    """
    pal = PALETTES[palette_key]
    min_dim = min(width, height)
    headline_px = int(min_dim * 0.115)
    title_px = int(headline_px * 1.35)
    sub_px = int(min_dim * 0.038)

    offsets = script.offsets()
    total = script.total_seconds
    esc = html.escape

    scene_blocks: list[str] = []
    tl_lines: list[str] = []
    for i, (scene, start) in enumerate(zip(script.scenes, offsets, strict=False)):
        dur = scene.duration
        accent = pal["accents"][i % len(pal["accents"])]
        kind = scene.kind
        headline = script.title if kind == "title" else scene.visual
        sub = scene.text if len(scene.text) <= 140 else scene.text[:137].rsplit(" ", 1)[0] + "…"
        t0 = start
        tl = (
            f'  tl.fromTo("#s{i} .scene-bg", {{ scale: 1.06 }}, '
            f'{{ scale: 1, duration: {dur:.3f}, ease: "none" }}, {t0:.3f});\n'
            f'  tl.fromTo("#s{i} .headline", {{ opacity: 0, y: 46, filter: "blur(14px)" }}, '
            f'{{ opacity: 1, y: 0, filter: "blur(0px)", duration: 0.65, '
            f'ease: "power4.out" }}, {t0 + 0.12:.3f});\n'
            f'  tl.fromTo("#s{i} .sub", {{ opacity: 0, y: 22 }}, '
            f'{{ opacity: 1, y: 0, duration: 0.5, ease: "power2.out" }}, {t0 + 0.30:.3f});\n'
        )
        if kind == "title":
            tl += (
                f'  tl.fromTo("#s{0} .headline", {{ scale: 1.08 }}, '
                f'{{ scale: 1, duration: {max(dur - 0.7, 1.0):.3f}, ease: "power1.inOut" }}, {t0:.3f});\n'
            )
        if kind == "outro":
            tl += (
                f'  tl.to("#s{i} .headline", {{ y: -26, duration: {max(dur - 0.6, 1.0):.3f}, '
                f'ease: "power1.in" }}, {t0 + 0.4:.3f});\n'
            )
        tl += (
            f'  tl.to("#s{i}", {{ opacity: 0, duration: 0.25, ease: "power1.in" }}, '
            f'{max(t0 + dur - 0.25, t0 + 0.05):.3f});\n'
        )
        tl_lines.append(tl)
        scene_blocks.append(
            f'    <section id="s{i}" class="scene clip" '
            f'data-start="{start:.3f}" data-duration="{dur:.3f}" data-track-index="0" '
            f'style="--accent:{accent}">\n'
            f'      <div class="scene-bg" style="background: {_scene_background(i, accent)}"></div>\n'
            f'      <h2 class="headline{" is-title" if kind == "title" else ""}">{esc(headline)}</h2>\n'
            f'      <p class="sub">{esc(sub)}</p>\n'
            f"    </section>\n"
        )

    css = f"""
      * {{ margin: 0; padding: 0; box-sizing: border-box; }}
      html, body {{
        width: {width}px; height: {height}px; overflow: hidden;
        background: {pal['ground']};
        font-family: "Avenir Next", "Segoe UI", -apple-system, "Helvetica Neue", Arial, sans-serif;
        -webkit-font-smoothing: antialiased;
      }}
      #root {{ position: relative; width: 100%; height: 100%; }}
      .scene {{
        position: absolute; inset: 0;
        display: flex; flex-direction: column; justify-content: center;
        align-items: flex-start; padding: 12% 9%;
      }}
      .scene-bg {{ position: absolute; inset: 0; }}
      .headline {{
        position: relative; color: {pal['ink']};
        font-size: {headline_px}px; font-weight: 800; line-height: 1.05;
        letter-spacing: -0.02em; max-width: 92%;
      }}
      .headline.is-title {{ font-size: {title_px}px; }}
      .sub {{
        position: relative; margin-top: {int(sub_px * 1.1)}px;
        color: {pal['ink']}; opacity: 0.82;
        font-size: {sub_px}px; font-weight: 400; line-height: 1.35; max-width: 88%;
      }}
    """

    js = (
        "  const tl = gsap.timeline({ paused: true });\n"
        + "".join(tl_lines)
        + '  window.__timelines["main"] = tl;\n  tl.seek(0);\n'
    )

    return (
        "<!doctype html>\n"
        f'<html lang="en">\n  <head>\n    <meta charset="UTF-8" />\n'
        f'    <meta name="viewport" content="width={width}, height={height}" />\n'
        f'    <script src="{_GSAP_CDN}"></script>\n'
        f"    <style>{css}    </style>\n  </head>\n  <body>\n"
        f'    <div id="root" data-composition-id="main" data-start="0" '
        f'data-duration="{total:.3f}" data-width="{width}" data-height="{height}" data-fps="{fps}">\n'
        + "".join(scene_blocks) +
        "    </div>\n"
        f"    <script>\n{js}    </script>\n  </body>\n</html>\n"
    )


def scaffold_project(project: Path, html_content: str, name: str) -> None:
    """Write the minimal project files `hyperframes render` expects."""
    project.mkdir(parents=True, exist_ok=True)
    (project / "index.html").write_text(html_content, encoding="utf-8")
    (project / "hyperframes.json").write_text(
        json.dumps(
            {
                "$schema": "https://hyperframes.heygen.com/schema/hyperframes.json",
                "registry": "https://raw.githubusercontent.com/heygen-com/hyperframes/main/registry",
                "paths": {
                    "blocks": "compositions",
                    "components": "compositions/components",
                    "assets": "assets",
                },
                "media": {"autoProxy": True},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (project / "meta.json").write_text(
        json.dumps(
            {"id": name, "name": name, "createdAt": time.strftime("%Y-%m-%dT%H:%M:%SZ")},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (project / "package.json").write_text(
        json.dumps(
            {"name": name, "private": True, "type": "module", "scripts": {}},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Node / HyperFrames runtime
# ---------------------------------------------------------------------------

def _npx() -> str | None:
    return shutil.which("npx")


_GSAP_CDN = "https://cdn.jsdelivr.net/npm/gsap@3.15.0/dist/gsap.min.js"
_GSAP_LOCAL = "assets/gsap.min.js"


def _local_hyperframes() -> tuple[str, Path, Path] | None:
    """Find the explicitly provisioned renderer and its matching local GSAP."""
    from ..studio.motion import runtime

    try:
        return runtime()
    except (OSError, RuntimeError):
        return None


def _hyperframes_provisioned() -> bool:
    return _local_hyperframes() is not None


def prerequisites(timeout: float = 180.0) -> tuple[bool, str]:
    """(ok, detail): is the HyperFrames renderer usable from this machine?

    Fast path: `npx hyperframes --version` (the package is usually already in
    the npx cache; the first run downloads it). `--version` is not guaranteed
    on every CLI build, so a non-zero exit is not an automatic failure —
    the render itself would still work.

    Results are cached per-process for 300 seconds, keyed by timeout.
    """
    now = time.monotonic()
    with _PREREQ_LOCK:
        cached = _PREREQ_CACHE.get(timeout)
        if cached is not None and now - cached[0] < _PREREQ_TTL:
            return cached[1]
    result = _probe_prerequisites(timeout)
    with _PREREQ_LOCK:
        _PREREQ_CACHE[timeout] = (now, result)
    return result


def _probe_prerequisites(timeout: float) -> tuple[bool, str]:
    from . import network

    if network.current_mode() is not network.NetworkMode.EXTERNAL:
        if _hyperframes_provisioned():
            return True, "hyperframes provisioned locally (network mode forbids the npx fetch)"
        return False, ("hyperframes not provisioned: set REELFORGE_MOTION_HYPERFRAMES_DIR to a trusted "
                       "local HyperFrames package with vendored GSAP 3.15.0 and install Node.js.")
    npx = _npx()
    if not npx:
        return False, "no-node: npx not found on PATH (install Node.js 20+)"
    try:
        proc = subprocess.run(
            [npx, "--yes", "hyperframes", "--version"],
            capture_output=True, text=True, timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
        )
        version = (proc.stdout or proc.stderr or "").strip().splitlines()
        version = version[-1] if version else ""
        if proc.returncode == 0 and version:
            return True, f"hyperframes {version} via {npx}"
        return True, f"npx {npx} found; version probe inconclusive (exit {proc.returncode})"
    except (OSError, subprocess.SubprocessError) as exc:
        return True, f"npx found but version probe failed: {exc}"


_PREREQ_CACHE: dict[float, tuple[float, tuple[bool, str]]] = {}
_PREREQ_LOCK = threading.Lock()
_PREREQ_TTL = 300.0


def _reset_prerequisites_cache() -> None:
    """Clear the prerequisites result cache (for tests)."""
    with _PREREQ_LOCK:
        _PREREQ_CACHE.clear()
def render_video(
    project: Path,
    out_mp4: Path,
    *,
    fps: int = 30,
    timeout: float = 1800.0,
    log=None,
) -> Path:
    """Render the composition directory to an MP4 (video only, no audio)."""
    from . import network

    project = project.resolve()
    env = None
    if network.current_mode() is not network.NetworkMode.EXTERNAL:
        provisioned = _local_hyperframes()
        if provisioned is None:
            raise MotionError("hyperframes not provisioned: set REELFORGE_MOTION_HYPERFRAMES_DIR")
        node, cli, gsap = provisioned
        asset = project / _GSAP_LOCAL
        asset.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(gsap, asset)
        html = project / "index.html"
        html.write_text(html.read_text(encoding="utf-8").replace(_GSAP_CDN, _GSAP_LOCAL), encoding="utf-8")
        launcher = [node, str(cli)]
        env = dict(os.environ, DO_NOT_TRACK="1", NPM_CONFIG_OFFLINE="true", HF_HUB_OFFLINE="1")
    else:
        npx = _npx()
        if not npx:
            raise MotionError("npx not found on PATH — install Node.js 20+ for HyperFrames")
        launcher = [npx, "--yes", "hyperframes"]
    out_mp4 = out_mp4.resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        *launcher, "render", str(project),
        "-o", str(out_mp4),
        "--format", "mp4",
        "-q", "looks",
        "-f", str(fps),
        "--quiet",
    ]
    log and log(f"hyperframes render {project.name} -> {out_mp4.name}")
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True, text=True, timeout=timeout, cwd=str(project), env=env,
            encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
        )
    except subprocess.TimeoutExpired as exc:
        raise MotionError(f"hyperframes render timed out after {timeout:.0f}s") from exc
    if proc.returncode != 0 or not out_mp4.is_file():
        combined = (proc.stderr or "") + "\n" + (proc.stdout or "")
        tail = "\n".join(combined.strip().splitlines()[-15:])
        raise MotionError(f"hyperframes render failed (exit {proc.returncode}):\n{tail}")
    return out_mp4


# ---------------------------------------------------------------------------
# Narration assembly
# ---------------------------------------------------------------------------

def assemble_narration(
    wavs: list[tuple[Path, float]],
    total: float,
    out_wav: Path,
    *,
    log=None,
) -> Path:
    """Mix per-scene WAVs at their timeline offsets into one narration track.

    `wavs` is [(scene wav, start offset seconds)] in scene order; `total` is
    the film length (sum of scene durations).
    """
    if not wavs:
        raise MotionError("no narration audio to mix")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    # Measured scenes are sequential. Rebase each batch to avoid Windows command
    # length limits, hundreds of open decoders and ever-growing delay buffers.
    batch = 24
    if len(wavs) > batch:
        with tempfile.TemporaryDirectory(dir=out_wav.parent) as tmp:
            listing = Path(tmp) / "parts.txt"
            with listing.open("w", encoding="ascii") as manifest:
                for i in range(0, len(wavs), batch):
                    start = round(wavs[i][1], 3) if i else 0.0
                    end = round(wavs[i + batch][1], 3) if i + batch < len(wavs) else total
                    part = Path(tmp) / f"part-{i}.wav"
                    local = [(path, max(0.0, t - start)) for path, t in wavs[i:i + batch]]
                    assemble_narration(local, end - start, part)
                    manifest.write(f"file {part.name}\n")
            ffmpeg(["-f", "concat", "-i", listing, "-c:a", "copy", "-rf64", "auto", out_wav],
                   timeout=max(600, total))
        if log:
            log(f"narration mix {len(wavs)} scenes -> {out_wav.name} ({total:.1f}s)")
        return out_wav
    inputs: list[str] = []
    parts: list[str] = []
    for i, (wav, offset) in enumerate(wavs):
        ms = max(0, int(offset * 1000))
        inputs += ["-i", str(wav)]
        parts.append(f"[{i}]adelay={ms}|{ms}[a{i}]")
    n = len(wavs)
    # Never rely on timestamps from amix for the end condition: missing PTS
    # combined with unbounded apad can otherwise write silence indefinitely.
    samples = round(total * 44100)
    pad = f"aresample=44100,apad=whole_len={samples},atrim=end_sample={samples},asetpts=N/SR/TB"
    if n == 1:
        fc = f"{parts[0]};[a0]{pad}"
    else:
        mix = "".join(f"[a{i}]" for i in range(n))
        fc = (
            ";".join(parts)
            + f";{mix}amix=inputs={n}:normalize=0:dropout_transition=0,{pad}"
        )
    ffmpeg(
        inputs + ["-filter_complex", fc, "-ar", "44100", "-ac", "2", str(out_wav)],
        timeout=600,
    )
    log and log(f"narration mix {n} scene(s) -> {out_wav.name} ({total:.1f}s)")
    return out_wav


def mux(video: Path, audio: Path, out_mp4: Path, *, log=None,
        lufs: float | None = None) -> Path:
    """Copy the rendered video and mux the narration as AAC.

    lufs: when set, the narration is normalised to this integrated loudness
    target via the shared `_loudnorm_filter` helper (which measures whether
    precompression is needed), then resampled to 48 kHz stereo for AAC output.
    None = mux the narration untouched (legacy behaviour).
    """
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    args = ["-i", str(video), "-i", str(audio), "-map", "0:v:0"]
    if lufs is not None:
        from .render import _loudnorm_filter
        af = _loudnorm_filter(audio, lufs, preview=False)
        args += [
            "-filter_complex", f"[1:a]{af}[a]",
            "-map", "[a]",
            "-ar", "48000", "-ac", "2",
        ]
    else:
        args += ["-map", "1:a:0"]
    args += [
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    ffmpeg(args, timeout=900)
    log and log(f"mux {video.name} + {audio.name} -> {out_mp4.name}")
    return out_mp4
