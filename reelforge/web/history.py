"""ReelForge session history loader."""
import json
import os
import re
from pathlib import Path

_SESSION_RE = re.compile(r"[0-9a-f]{12}")
_JOB_RE = re.compile(r"job-[0-9]{3,}")
_VALID_MODES = frozenset({"short", "longform", "motion", "render"})
_VALID_STATUSES = frozenset(
    {"completed", "failed", "cancelled", "running", "interrupted"}
)
_STATUS_MAP = {"running": "interrupted"}
_MAX_MANIFEST_BYTES = 1 << 20


def _resolve_child(child: Path, jobs: Path) -> bool:
    """Return True when child and jobs resolve to themselves (no symlinks)."""
    try:
        return child.resolve(strict=True) == child and jobs.resolve(strict=True) == jobs
    except (OSError, RuntimeError):
        return False


def _artifact(data: dict, key: str, workspace: Path) -> Path | None:
    """Return resolved artifact path within workspace if file exists."""
    val = data.get(key)
    if not isinstance(val, str) or not val:
        return None
    try:
        p = (workspace / val).resolve(strict=True)
        if not p.is_relative_to(workspace.resolve()) or not p.is_file():
            return None
        if key == "output" and p.suffix.lower() != ".mp4":
            return None
        if key == "edl" and p.suffix.lower() != ".json":
            return None
        return p
    except (OSError, RuntimeError, ValueError):
        return None


def load_history(work_root: Path, limit: int) -> list[dict]:
    """Load latest valid session manifests from work_root."""
    if limit <= 0:
        return []
    try:
        root = work_root.resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        return []
    entries: list[tuple[float, dict]] = []
    seen: dict[str, tuple[float, dict]] = {}
    try:
        children = sorted(root.iterdir())
    except (OSError, RuntimeError):
        return []
    for child in children:
        if not _SESSION_RE.fullmatch(child.name):
            continue
        jobs = child / "jobs"
        if not _resolve_child(child, jobs):
            continue
        try:
            job_dirs = sorted(jobs.iterdir())
        except (OSError, RuntimeError):
            continue
        for jd in job_dirs:
            if not _JOB_RE.fullmatch(jd.name) or not jd.is_dir():
                continue
            mf = jd / "manifest.json"
            try:
                if mf.resolve(strict=True) != mf or not mf.is_file():
                    continue
                with open(mf, "rb") as fh:
                    raw = fh.read(_MAX_MANIFEST_BYTES + 1)
                if len(raw) > _MAX_MANIFEST_BYTES:
                    continue
                data = json.loads(raw.decode("utf-8"))
            except (OSError, RuntimeError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            sv = data.get("schema_version")
            if type(sv) is not int or sv != 1:
                continue
            mode = data.get("mode")
            status = data.get("status")
            if not isinstance(mode, str) or mode not in _VALID_MODES:
                continue
            if not isinstance(status, str) or status not in _VALID_STATUSES:
                continue
            status = _STATUS_MAP.get(status, status)
            try:
                mtime = mf.stat().st_mtime
            except OSError:
                continue
            prev = seen.get(child.name)
            if prev is not None and prev[0] >= mtime:
                continue
            entry = {
                "id": child.name,
                "mode": mode,
                "status": status,
                "manifest": str(mf),
                "input": _artifact(data, "source", child) if mode != "motion" else None,
                "output": _artifact(data, "output", child),
                "edl": _artifact(data, "edl", child),
            }
            seen[child.name] = (mtime, entry)
    entries = list(seen.values())
    entries.sort(key=lambda t: (t[0], t[1]["id"]), reverse=True)
    return [e for _, e in entries[:limit]][::-1]
