"""Studio status projection. The current status and archived attempts are the records."""

from __future__ import annotations

import re
import time

from fastapi import HTTPException

from ..studio import load, save
from ..studio.events import Progress
from .queue_api import ACTIVE, ID, hidden


class Stopped(Exception):
    pass


def problem(exc, stage):
    # Provider errors may quote full prompts, URLs, credentials or subprocess commands.
    detail = str(exc).lower()
    if "no responsive" in detail or "provider" in detail:
        return "No responsive local model. Test connections and check the network profile."
    if "qa " in detail or "artifact" in detail:
        return "Output did not pass validation. Review QA before rendering again."
    if isinstance(exc, (ImportError, FileNotFoundError)):
        return "Missing prerequisite. Check the setup profile and local model files."
    remedy = {
        "Narration": "Check local Ming, the selected voice and offline alignment weights.",
        "Rendering": "Check Node, Chromium and HyperFrames.",
        "Planning": "Test model connections or edit the script offline.",
        "Audio": "Check FFmpeg and the sound library.",
    }
    return f"{stage} failed ({type(exc).__name__}). " + remedy.get(
        stage, "Check dependencies and available space."
    )


def event(s, text: str) -> bool:
    """Project progress onto the legacy status fields; never re-save a settled attempt."""
    if s.get("state", "running") != "running":
        return False
    units = None
    if isinstance(text, Progress):
        stage = text.stage
        if text.step is not None:
            current, total = text.step
            prefix = "Scene " if stage in ("Narration", "Rendering") else ""
            units = f"{prefix}{current}/{total}"
        message = text.public_message
    else:
        # Legacy callbacks may still supply a storyboard count or private provider names.
        stage = s["stage"]
        message = str(text)
        if message.startswith("Local models:"):
            message = "Model discovery finished"
        elif count := re.fullmatch(r"Storyboard: (\d+/\d+) scenes", message):
            units = count[1]
    s.update(stage=stage, units=units, updated=time.time())
    s["log"] = [*s["log"][-39:], message[:240]]
    return True


class Records:
    def restore(self):
        self.records = {}
        self.tokens = {}
        for path in self.root.glob("*"):
            try:
                if self.folder(path.name) != path or not path.is_dir():
                    continue
                for file in [*path.glob(".attempt-*.json"), path / "status.json"]:
                    if not file.is_file() or file.resolve() != file:
                        continue
                    try:
                        s = load(file)
                    except (OSError, ValueError):
                        continue
                    if not isinstance(s, dict) or not isinstance(s.get('action'), str):
                        continue
                    key = s.get("id")
                    if not isinstance(key, str) or len(key) != 32 or not ID.fullmatch(key):
                        continue
                    if s.get("state") in ACTIVE:
                        s.update(state="interrupted", stage="Interrupted", updated=file.stat().st_mtime)
                        save(file, s)
                    self.records[key] = path, s
            except (ValueError, OSError, AttributeError, HTTPException):
                continue

    def lookup(self, key):
        if not hidden(self.root.parent, key):
            return self.records.get(key)
        return None

    def detail(self, key):
        with self.lock:
            found = self.lookup(key)
            if not found:
                raise HTTPException(404, "Unknown job")
            path, s = found
            state = s["state"]
            now = time.time() if state in ACTIVE else s.get("updated", 0)
            return dict(
                id=key,
                name=path.name,
                args={"kind": "studio", "mode": s["action"]},
                stage=s.get("stage", state),
                status="completed" if state == "done" else state,
                elapsed=max(0, int(now - s.get("created", now))),
                updated=s.get("updated"),
                attempt=s.get("attempt", 1),
                units=s.get("units"),
                error=s.get('error') if 'created' in s else None,
                log=list(s.get('log', [])) if 'created' in s else [],
                release=s.get('release') if state == 'done' else None,
            )

    def history(self):
        with self.lock:
            return [self.detail(k) for k in reversed(self.records) if self.lookup(k)]

    def cancel(self, key):
        with self.lock:
            if not self.lookup(key):
                raise HTTPException(404, "Unknown job")
            path, s = self.records[key]
            if key not in self.tokens or s["state"] not in ACTIVE:
                raise HTTPException(409, "Production finished")
            self.tokens[key].set()
            s.update(state="cancelling", stage="Cancelling", updated=time.time())
            save(path / "status.json", s)
            return {"id": key, "status": "cancelling"}
