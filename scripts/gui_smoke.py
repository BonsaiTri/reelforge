"""Drive a *packaged* ReelForge exactly like the GUI does, end to end.

Used by `.github/workflows/gui-release.yml` on all three runners. It is the
only check that proves the shipped artifact can actually edit a video: the
bundle starts, the UI is served, the API accepts a multipart upload, the job
runs the real pipeline (probe -> ASR -> proxy -> signals -> plan -> render) and
`/preview/{id}` streams back a playable file.

Usage:
    python scripts/gui_smoke.py <base-url> <input.mp4>

Exit code 0 only if the job completed and the render is a non-empty MP4.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
import uuid
from pathlib import Path

POLL_SECONDS = 15
POLL_LIMIT = 240  # 60 min: a first ASR model download can be slow on CI


def _multipart(url: str, fields: dict[str, str], name: str, path: Path) -> dict:
    boundary = uuid.uuid4().hex
    chunks: list[bytes] = []
    for key, value in fields.items():
        chunks.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode()
        )
    chunks.append(
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; '
            f'filename="{path.name}"\r\nContent-Type: video/mp4\r\n\r\n'
        ).encode()
    )
    chunks.append(path.read_bytes())
    chunks.append(f"\r\n--{boundary}--\r\n".encode())
    body = b"".join(chunks)
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())


def _get(url: str, timeout: float = 60) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read()


def main(argv: list[str]) -> int:
    base = argv[1].rstrip("/")
    media = Path(argv[2])
    if not media.is_file():
        print(f"error: no such input: {media}", file=sys.stderr)
        return 2

    # 1. the UI is really there, not just an API
    page = _get(base + "/").decode("utf-8", "replace")
    for needle in ("Drop a video here", "/api/doctor", "Forge it"):
        if needle not in page:
            print(f"error: served page is missing {needle!r}", file=sys.stderr)
            return 1
    print("ui ok")

    # 2. the environment report resolves
    doctor = json.loads(_get(base + "/api/doctor"))
    print("doctor ready:", doctor["ready"], "blocking:", doctor["blocking"])
    if doctor["blocking"]:
        print("error: blocker present, cannot render:", doctor["blocking"], file=sys.stderr)
        return 1

    # 3. run a real edit. `dry_run` stays off: the whole point is the render.
    job = _multipart(
        base + "/run",
        {
            "mode": "short",
            "aspect": "9:16",
            "target": "6",
            "crf": "28",
            "profile": "generic",
            "preset": "shorts-punchy",
            "auto_reframe": "0",
            "no_captions": "0",
            "dry_run": "0",
            "note": "smoke test",
        },
        "file",
        media,
    )
    job_id = job["id"]
    print("submitted:", job_id)

    snap: dict = {}
    deadline = time.monotonic() + POLL_SECONDS * POLL_LIMIT
    while time.monotonic() < deadline:
        snap = json.loads(_get(f"{base}/jobs/{job_id}", timeout=30))
        if snap["status"] != "running":
            break
        time.sleep(POLL_SECONDS)
    else:
        print("error: job never finished", file=sys.stderr)
        return 1

    print("status:", snap["status"], "progress:", snap.get("progress"))
    if snap["status"] != "completed":
        print("error:", snap.get("error"), file=sys.stderr)
        for line in (snap.get("log") or [])[-20:]:
            print("  ", line, file=sys.stderr)
        return 1

    # 4. the render is a real, playable MP4
    data = _get(f"{base}/preview/{job_id}", timeout=120)
    if len(data) < 10_000:
        print(f"error: preview is only {len(data)} bytes", file=sys.stderr)
        return 1
    if b"ftyp" not in data[:64]:
        print("error: preview is not an MP4 (no ftyp box)", file=sys.stderr)
        return 1
    edl = json.loads(_get(f"{base}/edl/{job_id}", timeout=30))
    print(f"preview ok: {len(data) / 1024:.0f} KB, {len(edl['clips'])} clip(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
