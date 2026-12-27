"""Single-operator studio. Jobs are durable, never auto-replayed after a restart."""

from __future__ import annotations

import itertools
import logging
import queue
import re
import threading
import time
import wave
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from pydantic import Field

from ..studio import Brief, Project, Record, digest, load, save
from ..studio.library import Sources, decode, read_library, resolve, scan, search
from .production import Records, Stopped, event, problem
from .queue_api import ACTIVE, ID, hidden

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


class Studio(Records):
    def __init__(self, root, registry):
        self.root = root.resolve()
        self.pending = queue.PriorityQueue()
        self.sequence = itertools.count()
        self.active = set()
        self.registry = registry
        self.lock = registry.lock
        self.worker = None
        self.restore()

    def folder(self, name):
        path = self.root / name
        if (
            not NAME.fullmatch(name)
            or name.lower() == "voices"
            or path.is_reserved()
            or path.resolve() != path
            or path.is_symlink()
        ):
            raise HTTPException(400, "Invalid project name")
        return path

    def status(self, path):
        with self.lock:
            state = optional(path / "status.json") or {"state": "idle", "log": []}
            if hidden(self.root.parent, state.get("id", "")):
                return {"state": "idle", "log": []}
            if path not in self.active and state["state"] in ACTIVE:
                state["state"] = "interrupted"
            if "created" not in state:
                state['log'] = []
                state.pop('error', None)
            return {k: v for k, v in state.items() if k not in ("request", "fingerprint")}

    def submit(self, name, job, request_id=None):
        path = self.folder(name)
        with self.lock:
            if self.registry.policy:
                raise HTTPException(409, "Server is stopping")
            fingerprint = digest([name, job.model_dump()])
            if request_id:
                if not re.fullmatch("[a-f0-9]{32}", request_id):
                    raise HTTPException(422, "Invalid request key")
                for key, (_, old) in self.records.items():
                    if old.get("request") == request_id:
                        if old["fingerprint"] != fingerprint or not self.lookup(key):
                            raise HTTPException(409, "Request key used or removed")
                        return {"id": key}
            if path in self.active:
                raise HTTPException(409, "Project is busy")
            if len(self.active) >= 20:
                raise HTTPException(429, "Queue full")
            board = optional(path / "project.json")
            if board and (path / 'project.review.json').is_file():
                from ..review import Review

                try:
                    proposal = Review.open(path / 'project.json', studio=True)
                except (OSError, ValueError, TypeError, KeyError) as exc:
                    raise HTTPException(409, 'Review unavailable. Check project.review.json.') from exc
                for index, item in enumerate(proposal.data.items):
                    if item.locked and (not job.project or index >= len(job.project.scenes)
                                        or job.project.scenes[index] != item.value):
                        raise HTTPException(409, 'A scene is locked. Reopen the project before editing.')
            if job.action in ("manual", "produce", "plan"):
                if not job.brief:
                    raise HTTPException(422, "A brief is required")
                stored = optional(path / "brief.json")
                if board or stored not in (None, job.brief.model_dump()):
                    # Same brief already planned — use the editor or a new name.
                    if stored is not None and stored == job.brief.model_dump():
                        raise HTTPException(409, "Choose a new name for a new brief")
                    # A changed brief on an unrendered project re-plans: drop
                    # the old board so plan() regenerates from the new brief.
                    # A rendered master locks the brief.
                    if (path / "release.json").is_file() or (path / "film.mp4").is_file():
                        raise HTTPException(
                            409, "A master already exists for this brief — choose a new name for a new brief"
                        )
                    if board and job.action != 'manual':
                        # Keep the last editable version recoverable if planning fails.
                        save(path / ('.board-' + digest(board) + '.json'), board)
                        (path / 'project.json').unlink(missing_ok=True)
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
                old = optional(path / "status.json") or {}
                if ID.fullmatch(old.get("id", "")):
                    save(path / (".attempt-" + old["id"] + ".json"), old)
                now = time.time()
                state = dict(
                    id=uuid4().hex,
                    action=job.action,
                    state="queued",
                    log=[],
                    voice=job.voice,
                    stage="Waiting for Studio worker",
                    created=now,
                    updated=now,
                    attempt=old.get("attempt", 0) + 1,
                    request=request_id,
                    fingerprint=fingerprint,
                )
                save(path / "status.json", state)
                self.records[state["id"]] = path, state
                self.tokens[state["id"]] = threading.Event()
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
            except Exception as exc:
                logging.error('Worker interrupted: %s; recovery required', type(exc).__name__)
                with self.lock:
                    state.update(state='interrupted', stage='Storage error', updated=time.time(),
                                 error='Check free space and permissions. Reopen the project to retry.')
                    state.pop('release', None)
            finally:
                with self.lock:
                    self.tokens.pop(state["id"], None)
                    self.active.discard(path)
                    self.pending.task_done()

    def run(self, path, job, state):
        from ..studio.events import Progress

        token = self.tokens[state["id"]]

        def log(message):
            with self.lock:
                if token.is_set():
                    raise Stopped()
                if event(state, message):
                    save(path / "status.json", state)

        try:
            with self.lock:
                state["state"] = "running"
                log(Progress("Preflight", "Starting " + job.action))
            board = job.project
            if job.action in ("plan", "produce"):
                from ..studio.director import plan

                log(Progress("Planning", "Model discovery and planning"))
                board = plan(path, job.brief, log=log)
                board.voice = job.voice
                save(path / "project.json", board)
            if job.action != "plan":
                from ..studio.finish import export

                preview = job.action == "preview"
                state["scenes"] = len(board.scenes)
                if job.action == "remix":
                    log(Progress("Audio", "Audio-only remix"))
                else:
                    log(Progress("Narration", "Ming: preparing narration"))
                out = export(path, board, preview=preview, remix=job.action == "remix", log=log)
                report = load(path / ("preview-release.json" if preview else "release.json"))
                if (
                    not out.is_file()
                    or not out.stat().st_size
                    or report["video"] != out.name
                    or report["sha"] != digest(out)
                    or not report["ok"]
                ):
                    raise RuntimeError("Invalid artifact")
                state["release"] = dict(
                    video=out.name, sha=report["sha"], frames=report["frames"], qa=state["log"][-1]
                )
        except Stopped:
            pass
        except Exception as exc:
            logging.warning('Production %s: %s at %s', state['id'], type(exc).__name__, state['stage'])
            state["error"] = problem(exc, state["stage"])
        with self.lock:
            final = "cancelled" if token.is_set() else "failed" if state.get("error") else "done"
            settled = dict(state, state=final, stage=final.title(), units=None, updated=time.time())
            if final != 'done':
                settled.pop('release', None)
            save(path / 'status.json', settled)
            state.clear()
            state.update(settled)


def mount(app: FastAPI, root: Path):
    from . import review

    studio = Studio(root / "studio", app.state.registry)
    app.state.studio = studio
    review.mount(app)  # Register before the generic project asset route.

    @app.get("/studio/api")
    def dashboard():
        projects = {}
        for folder in studio.root.glob("*"):
            if (
                NAME.fullmatch(folder.name)
                and folder.name != "voices"
                and folder.is_dir()
                and folder.resolve() == folder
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

        rows = []
        for index, raw in enumerate(Directors().health, 1):
            item = dict(raw)
            item['url'] = f'Provider {index}'
            rows.append(item)
        from ..engine.tts import TtsError
        try:
            ready = LocalMingTTS().available()
        except TtsError:
            ready = False
        return {'ming': ready, 'llms': rows}

    @app.get('/api/setup')
    def setup():
        from .setup import profile

        return profile(root)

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
    def submit(name: str, job: Job, request: Request):
        try:
            return studio.submit(name, job, request.headers.get('idempotency-key'))
        except OSError as exc:
            raise HTTPException(503, 'Cannot save project. Check storage and permissions.') from exc

    @app.get("/jobs/{key}/artifact")
    def artifact(key: str):
        job = studio.detail(key)
        release = job.get("release")
        if not release or job["status"] != "completed":
            raise HTTPException(404, "No verified release")
        response = asset(job["name"], release["video"])
        if digest(Path(response.path)) != release["sha"]:
            raise HTTPException(409, "This output has been replaced")
        return response

    @app.get("/studio/api/p/{name}/{file}")
    def asset(name: str, file: str):
        path = studio.folder(name) / file
        if file not in FILES or not path.is_file() or path.is_symlink():
            raise HTTPException(404, "Asset not found")
        return FileResponse(path, headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})
