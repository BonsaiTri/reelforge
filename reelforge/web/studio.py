"""Single-operator studio. Jobs are durable, never auto-replayed after a restart."""

from __future__ import annotations

import itertools
import logging
import queue
import re
import threading
import wave
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from pydantic import Field

from ..studio import Brief, Project, Record, digest, load, save
from ..studio.library import Sources, decode, read_library, resolve, scan, search

NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}")
FILES = {
    "film.mp4",
    "film.mov",
    "preview.mp4",
    "subtitles.srt",
    "project.json",
    "timeline.json",
    "qa.json",
    "preview-qa.json",
    "mix.wav",
    "voice.wav",
    "sfx.wav",
    "music.wav",
    "ambience.wav",
    "audio-edit.json",
}


class Job(Record):
    action: Literal["manual", "plan", "produce", "save", "preview", "render", "remix"]
    brief: Brief | None = None
    project: Project | None = None
    revision: str | None = None
    voice: str = Field(default="builtin", pattern=r"^[a-zA-Z0-9_-]{1,48}$")


def optional(path):
    return load(path) if path.is_file() else None


class Studio:
    def __init__(self, root):
        self.root = root.resolve()
        self.pending = queue.PriorityQueue()
        self.sequence = itertools.count()
        self.active = set()
        self.lock = threading.RLock()
        self.worker = None

    def folder(self, name):
        path = self.root / name
        if (
            not NAME.fullmatch(name)
            or name.lower() == "voices"
            or path.is_reserved()
            or path.resolve().parent != self.root
            or path.is_symlink()
        ):
            raise HTTPException(400, "Invalid project name")
        return path

    def status(self, path):
        with self.lock:
            state = optional(path / "status.json") or {"state": "idle", "log": []}
            if path not in self.active and state["state"] in ("queued", "running"):
                state["state"] = "interrupted"
            return state

    def submit(self, name, job):
        path = self.folder(name)
        with self.lock:
            if path in self.active:
                raise HTTPException(409, "Project is busy")
            if len(self.active) >= 20:
                raise HTTPException(429, "Queue full")
            board = optional(path / "project.json")
            if job.action in ("manual", "produce", "plan"):
                if not job.brief:
                    raise HTTPException(422, "A brief is required")
                if board or (optional(path / "brief.json") not in (None, job.brief.model_dump())):
                    raise HTTPException(409, "Choose a new name for a new brief")
                if job.action == "manual":
                    from ..studio.director import manual_board

                    if not job.brief.script:
                        raise HTTPException(422, "Enter one or more script lines for manual editing")
                    project = manual_board(job.brief)
                    project.voice = job.voice
                    save(path / "brief.json", job.brief)
                    save(path / "project.json", project)
                    return {"revision": digest(project.model_dump())}
                save(path / "brief.json", job.brief)
            else:
                if not job.project or not board or job.revision != digest(board):
                    raise HTTPException(409, "Missing or changed storyboard; reopen it before editing")
                from ..studio.finish import lock_legacy, locked

                lock_legacy(path, board)
                if job.action == "remix":
                    try:
                        locked(path, job.project)
                    except (OSError, ValueError) as exc:
                        raise HTTPException(409, str(exc)) from exc
                save(path / "project.json", job.project)
                if job.action == "save":
                    return {"revision": digest(job.project.model_dump())}
            self.active.add(path)
            try:
                state = dict(id=uuid4().hex, action=job.action, state="queued", log=[], voice=job.voice)
                save(path / "status.json", state)
                self.pending.put(
                    (0 if job.action in ("preview", "plan") else 1, next(self.sequence), path, job, state)
                )
                if not self.worker or not self.worker.is_alive():
                    self.worker = threading.Thread(target=self.drain, daemon=True, name="studio-render")
                    self.worker.start()
                return {"id": state["id"]}
            except Exception:
                self.active.discard(path)
                raise

    def drain(self):
        while True:
            with self.lock:
                if self.pending.empty():
                    self.worker = None
                    return
                _, _, path, job, state = self.pending.get_nowait()
            try:
                self.run(path, job, state)
            except OSError:
                logging.exception("Unable to persist production status for %s", path.name)
            finally:
                with self.lock:
                    self.active.discard(path)
                    self.pending.task_done()

    def run(self, path, job, state):
        def log(message):
            state["log"].append(str(message)[:1000])
            with self.lock:
                save(path / "status.json", state)

        try:
            state["state"] = "running"
            log("Starting " + job.action)
            board = job.project
            if job.action in ("plan", "produce"):
                from ..studio.director import plan

                board = plan(path, job.brief, log=log)
                board.voice = job.voice
                save(path / "project.json", board)
            if job.action != "plan":
                from ..studio.finish import export

                export(path, board, preview=job.action == "preview", remix=job.action == "remix", log=log)
            state["state"] = "done"
        except Exception as exc:
            state["state"] = "failed"
            state["log"].append(f"{type(exc).__name__}: {exc}"[:1200])
        with self.lock:
            save(path / "status.json", state)


def mount(app: FastAPI, root: Path):
    studio = Studio(root / "studio")
    app.state.studio = studio

    @app.get("/studio")
    def page():
        return FileResponse(Path(__file__).parent / "ui/studio.html", headers={"Cache-Control": "no-store"})

    @app.get("/studio/api")
    def dashboard():
        projects = {}
        for folder in studio.root.glob("*"):
            if (
                NAME.fullmatch(folder.name)
                and folder.name != "voices"
                and folder.is_dir()
                and not folder.is_symlink()
                and (folder / "brief.json").exists()
            ):
                projects[folder.name] = studio.status(folder)
        voices = [
            p.stem for p in (studio.root / "voices").glob("voice-*.json") if p.with_suffix(".wav").exists()
        ]
        return {"projects": projects, "voices": ["builtin", *sorted(voices)]}

    @app.get("/studio/api/library")
    def library(q: str = "", kind: str = ""):
        sources, assets, errors = read_library(studio.root)
        hits = [
            {k: v for k, v in a.items() if k not in ("path", "stamp", "metadata")}
            for a in search(assets, q, kind)
        ]
        return dict(sources=sources, total=len(assets), items=hits, errors=errors[:20])

    @app.post("/studio/api/library")
    def configure(sources: Sources):
        try:
            scan(studio.root, sources)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        return library()

    @app.get("/studio/api/library/{asset_id}")
    def audition(asset_id: str):
        import io
        import subprocess

        sources, assets, _ = read_library(studio.root)
        try:
            x = decode(resolve(assets[asset_id], sources), 15, rate=24000)
        except (OSError, KeyError, ValueError, subprocess.SubprocessError) as e:
            raise HTTPException(404, "Audio unavailable. Rescan the library.") from e
        data = io.BytesIO()
        with wave.open(data, "wb") as wav:
            wav.setparams((2, 2, 24000, 0, "NONE", "not compressed"))
            wav.writeframes((x.clip(-1, 1) * 32767).astype("<i2").tobytes())
        return Response(data.getvalue(), media_type="audio/wav", headers={"Cache-Control": "no-store"})

    @app.post("/studio/api/probe")
    def probe():
        from ..engine.tts import LocalMingTTS
        from ..studio.director import Directors

        return {"ming": LocalMingTTS().available(), "llms": Directors().health}

    @app.post("/studio/api/voice")
    async def voice(request: Request):
        from ..studio.voice import register

        size = request.headers.get("content-length", "")
        if not size.isdigit() or int(size) > 6 * 1024**2 + 65536:
            raise HTTPException(413, "Reference limit: 6 MiB")
        try:
            async with request.form(max_files=1, max_fields=2) as form:
                audio = await form["audio"].read(6 * 1024**2 + 1)
                return {
                    "voice": register(
                        studio.root / "voices",
                        audio,
                        str(form["transcript"]),
                        authorized=form.get("authorized") == "yes",
                    )
                }
        except (KeyError, AttributeError, ValueError, wave.Error, EOFError, ZeroDivisionError) as e:
            raise HTTPException(422, "Provide an authorized 1–60s PCM WAV with its transcript") from e

    @app.get("/studio/api/p/{name}")
    def project(name: str):
        path = studio.folder(name)
        if not path.is_dir():
            raise HTTPException(404, "Project not found")
        board = optional(path / "project.json")
        return dict(
            project=Project.model_validate(board).model_dump() if board else None,
            audio=optional(path / "audio-edit.json"),
            brief=optional(path / "brief.json"),
            revision=digest(board) if board else None,
            status=studio.status(path),
            timeline=optional(path / "timeline.json"),
            release=optional(path / "release.json"),
            preview=optional(path / "preview-release.json"),
            files=sorted(file for file in FILES if (path / file).is_file()),
        )

    @app.post("/studio/api/p/{name}")
    def submit(name: str, job: Job):
        return studio.submit(name, job)

    @app.get("/studio/api/p/{name}/{file}")
    def asset(name: str, file: str):
        path = studio.folder(name) / file
        if file not in FILES or not path.is_file() or path.is_symlink():
            raise HTTPException(404, "Asset not found")
        return FileResponse(path, headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})
