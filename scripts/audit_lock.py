"""RF-18 supply-chain audit: every package pinned in uv.lock vs the OSV database.

Usage:
    uv export --all-extras --all-groups --format requirements-txt -o requirements-audit.txt
    python scripts/audit_lock.py requirements-audit.txt

Why not `pip-audit --lock`: the installed pip-audit (2.x via uvx) does not
parse uv.lock ("no lockfiles found"), and `-r` mode shells out to pip which
fails metadata generation for sdist-only deps (deepfilterlib) on Windows.
Querying the OSV API directly (the same source pip-audit uses) audits the
full lock — including the optional asr/align/diarize stacks that a plain
`uv sync` environment never installs.

Exit code: 0 = no known vulnerabilities, 1 = vulnerabilities found,
2 = a query failed (record it; do not treat as clean).
"""

from __future__ import annotations

import json
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

OSV_QUERY = "https://api.osv.dev/v1/query"
PIN_RE = re.compile(r"^([A-Za-z0-9_.\-]+)==(\S+)")


def parse_pins(path: str) -> list[tuple[str, str]]:
    pins: list[tuple[str, str]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            m = PIN_RE.match(line.strip())
            if m:
                pins.append((m.group(1), m.group(2)))
    return pins


def query_osv(item: tuple[str, str]) -> tuple[str, str, list[str], str | None]:
    name, version = item
    body = json.dumps(
        {"package": {"name": name, "ecosystem": "PyPI"}, "version": version}
    ).encode()
    req = urllib.request.Request(
        OSV_QUERY, data=body, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            vulns = json.loads(resp.read()).get("vulns", [])
        return name, version, [v.get("id", "?") for v in vulns], None
    except Exception as exc:  # network/parse failure — must be recorded, not hidden
        return name, version, [], str(exc)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    pins = parse_pins(argv[1])
    if not pins:
        print(f"no pinned requirements parsed from {argv[1]!r}")
        return 2
    print(f"auditing {len(pins)} pinned packages against OSV (PyPI ecosystem)")
    vulns: list[tuple[str, str, str]] = []
    failures: list[tuple[str, str, str]] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for name, version, ids, err in pool.map(query_osv, pins):
            if err:
                failures.append((name, version, err))
            for vid in ids:
                vulns.append((name, version, vid))
    for name, version, vid in vulns:
        print(f"VULN {name} {version} {vid}")
    for name, version, err in failures:
        print(f"QUERY FAILED {name} {version}: {err}")
    print(f"done: {len(vulns)} vulnerabilities, {len(failures)} query failures")
    return 1 if vulns else (2 if failures else 0)


if __name__ == "__main__":
    sys.exit(main(sys.argv))