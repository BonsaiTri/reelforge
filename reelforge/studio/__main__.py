"""python -m reelforge.studio --help"""

import argparse
import json
from pathlib import Path

from . import Brief, Project, load, save


def main():
    cli = argparse.ArgumentParser(description="ReelForge local studio")
    cli.add_argument(
        "action", choices=["probe", "plan", "produce", "render", "preview", "register", "library", "remix"]
    )
    cli.add_argument("--sources", type=Path, help="Library JSON with sfx, music, ambience path lists")
    cli.add_argument("--search", default="")
    cli.add_argument("folder", nargs="?", type=Path, default=Path("work/studio/film"))
    cli.add_argument("--brief", type=Path)
    cli.add_argument("--topic")
    cli.add_argument("--voice")
    cli.add_argument("--reference", type=Path)
    cli.add_argument("--transcript")
    cli.add_argument("--authorized", action="store_true")
    cli.add_argument("--timeout", type=int, default=120)
    cli.add_argument("--retries", type=int, default=1)
    a = cli.parse_args()
    from .director import Directors, plan

    root = a.folder.resolve()
    if a.action == "library":
        from .library import Sources, scan, search

        sources = Sources.model_validate(load(a.sources)) if a.sources else None
        _, assets, errors = scan(root.parent, sources)
        print(json.dumps(dict(total=len(assets), items=search(assets, a.search), errors=errors), indent=2))
        return
    if a.action == "remix" and a.voice:
        cli.error("Changing voice requires render, not remix")
    if a.action == "probe":
        print(json.dumps(Directors(a.timeout).health, indent=2))
        return
    if a.action == "register":
        from .voice import register

        if not a.reference or not a.transcript or not a.authorized:
            cli.error("Provide --reference, --transcript and --authorized")
        print(register(root.parent / "voices", a.reference.read_bytes(), a.transcript, authorized=True))
        return
    path = root / "project.json"
    if a.action in ("plan", "produce"):
        if path.exists():
            cli.error("Project exists. Use render to resume it or choose a new folder.")
        brief = (
            Brief(topic=a.topic) if a.topic else Brief.model_validate(load(a.brief or root / "brief.json"))
        )
        project = plan(root, brief, timeout=a.timeout, retries=a.retries)
    else:
        project = Project.model_validate(load(path))
    if a.voice:
        project = Project.model_validate({**project.model_dump(), "voice": a.voice})
        save(path, project)
    if a.action != "plan":
        from .finish import export

        print(export(root, project, preview=a.action == "preview", remix=a.action == "remix"))


if __name__ == "__main__":
    main()
