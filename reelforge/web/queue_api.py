"""Dashboard-only visibility and authorization. Never delete a job directory."""

from __future__ import annotations

import os
import re
import secrets
from pathlib import Path

from fastapi import HTTPException, Request, Response
from pydantic import BaseModel, Field

ID = re.compile(r"(?:[a-f0-9]{12}|[a-f0-9]{32})")
ACTIVE = {"queued", "running", "cancelling"}
FINISHED = {"completed", "done", "failed", "cancelled", "interrupted"}


class Selection(BaseModel):
    ids: list[str] = Field(min_length=1, max_length=100)


def hidden(root: Path, key: str) -> bool:
    return bool(ID.fullmatch(key)) and os.path.lexists(root / (".hidden-" + key))


def hide(root, key):
    # Exclusive creation is the commit point. No traversal of job, media or link targets.
    with (root / (".hidden-" + key)).open("xb"):
        pass


def authorize(request: Request):
    origin = request.headers.get("origin")
    token = request.headers.get("x-reelforge-session", "")
    if (
        not origin
        or origin != str(request.base_url).rstrip("/")
        or request.headers.get("sec-fetch-site", "same-origin") != "same-origin"
        or not secrets.compare_digest(token.encode(), request.app.state.csrf.encode())
    ):
        raise HTTPException(403, "Reopen the local dashboard and confirm again")


def mount(app):
    root, registry, studio = app.state.work_root, app.state.registry, app.state.studio
    app.state.csrf = secrets.token_urlsafe(32)

    @app.get("/api/session")
    def session(response: Response):
        response.headers["Cache-Control"] = "no-store"
        return {"token": app.state.csrf}

    def remove(key):
        if not ID.fullmatch(key):
            return 422, "invalid job ID"
        with registry.lock:
            if hidden(root, key):
                return 404, "already removed or unknown"
            job = registry.get(key)
            if job:
                with job.lock:
                    if job.status not in FINISHED or job.busy:
                        return 409, "wait for production to settle"
                    hide(root, key)
                    del registry.jobs[key]
            else:
                found = studio.lookup(key)
                if not found:
                    return 404, "already removed or unknown"
                path, state = found
                if state["state"] not in FINISHED or key in studio.tokens:
                    return 409, "wait for production to settle"
                hide(root, key)
            return 200, "hidden"

    def one(key):
        try:
            code, reason = remove(key)
        except OSError:
            code, reason = 503, "cannot save history; check storage and permissions"
        return dict(id=key[:64], status=code, reason=reason)

    @app.delete("/jobs/{key}")
    def delete(key: str, request: Request, response: Response):
        authorize(request)
        result = one(key)
        response.status_code = result["status"]
        return result

    @app.post("/jobs/delete")
    def bulk(body: Selection, request: Request):
        authorize(request)
        return {"results": [one(key) for key in body.ids]}
