"""Admission and shutdown share the same registry mutex as enqueue, resume and hide."""

from __future__ import annotations

import hashlib
import logging
import os
import secrets
import threading
import time
from typing import Literal

from fastapi import BackgroundTasks, HTTPException, Request, Response
from pydantic import BaseModel

from .queue_api import ACTIVE, authorize


class Stop(BaseModel, extra="forbid"):
    policy: Literal["idle", "drain", "cancel"]
    intent: str


def mount(app):
    state = app.state
    registry, studio = state.registry, state.studio
    state.owner = {"pid": os.getpid(), "instance": secrets.token_hex(24)}
    state.stop_listener = None
    state.terminate = None
    state.phase = "ready"

    def active():
        return [j for j in registry.jobs.values() if j.busy or j.status in ACTIVE]

    def snapshot():
        keys = sorted([j.id for j in active()] + list(studio.tokens))
        intent = hashlib.sha256((state.owner["instance"] + ":".join(keys)).encode()).hexdigest()
        return dict(
            owner=state.owner, policy=registry.policy, phase=state.phase, active=len(keys), intent=intent
        )

    @app.get("/api/system")
    def system(response: Response):
        response.headers["Cache-Control"] = "no-store"
        with registry.lock:
            return snapshot()

    def supervise():
        deadline = time.monotonic() + 45
        escalated = False
        while True:
            with registry.lock:
                if not active() and not studio.tokens:
                    state.phase = "closing"
                    break
            if registry.policy == "cancel" and time.monotonic() >= deadline and not escalated:
                escalated = True
                logging.warning("Cancellation grace expired; waiting for checkpoint or provider timeout")
                state.phase = "waiting for checkpoint"
                if state.terminate:
                    try:
                        state.terminate()
                    except OSError:
                        logging.exception("Owned child shutdown failed")
            time.sleep(0.15)
        # No worker still owns a record. Allow the final status to be observed.
        registry.executor.shutdown(wait=True)
        if studio.worker:
            studio.worker.join(timeout=5)
        time.sleep(1)
        state.stop_listener()

    @app.post("/api/system/shutdown", status_code=202)
    def stop(body: Stop, request: Request, background: BackgroundTasks):
        authorize(request)
        with registry.lock:
            if state.stop_listener is None:
                raise HTTPException(409, "Embedded server: stop it through its host")
            if registry.policy:
                if body.policy != registry.policy:
                    raise HTTPException(409, "Shutdown already in progress")
                return snapshot()
            now = snapshot()
            if body.intent != now["intent"] or (now["active"] and body.policy == "idle"):
                raise HTTPException(409, "Work changed. Review the active count and confirm again.")
            registry.policy = body.policy
            state.phase = {"idle": "stopping", "drain": "draining", "cancel": "cancelling"}[body.policy]
            if body.policy == "cancel":
                for job in active():
                    with job.lock:
                        if job.status in ACTIVE:
                            job.cancel.set()
                            job.stage = "cancelling"
                for key in list(studio.tokens):
                    try:
                        studio.cancel(key)
                    except HTTPException:
                        pass  # worker already at its final checkpoint
                    except OSError:
                        logging.exception("Cannot persist cancellation; recovery required")
            # Start only after Starlette has sent the acknowledgement.
            thread = threading.Thread(target=supervise, name="shutdown", daemon=True)
            background.add_task(thread.start)
            return snapshot()
