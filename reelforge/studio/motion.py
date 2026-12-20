"""Trusted, seekable HyperFrames scene compiler. All editorial text stays in escaped DOM nodes."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from html import escape
from pathlib import Path

from ..engine.encoders import probe_encoder
from ..engine.ffmpeg import ffprobe
from ..engine.motion import scaffold_project
from ..engine.scheduler import get_scheduler
from . import digest, load, save


def runtime():
    from ..config import user_data_dir

    local = Path(os.environ.get('REELFORGE_HOME') or user_data_dir()) / 'runtime'
    tree = Path('hyperframes-pkg/node_modules/hyperframes')
    default = local / tree
    if not default.is_dir():
        default = Path(__file__).resolve().parents[2] / 'tools' / tree
    package = Path(os.getenv('REELFORGE_MOTION_HYPERFRAMES_DIR') or default).expanduser().resolve()
    portable = local / 'node' / ('node.exe' if os.name == 'nt' else 'node')
    node = str(portable) if portable.is_file() else shutil.which('node')
    cli = package / "bin/hyperframes.mjs"
    gsap = package / "dist/vendor/npm/gsap@3.15.0/dist/gsap.min.js"
    if not node or not cli.is_file() or not gsap.is_file():
        raise RuntimeError("Provision Node, HyperFrames and local GSAP first (docs/STUDIO.md)")
    return node, cli, gsap


def text(x, y, s, size, width, color="white"):
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" data-fit="{width}" text-anchor="middle" '
        f'font-weight="700" fill="{color}">{escape(s)}</text>'
    )


def diagram(s):
    labels = s.labels
    n = len(labels)
    if s.graphic == "storm":
        hills = "".join(
            f'<path d="M0 396 L{points} V450 H0Z" fill="{color}"/>'
            for points, color in [
                ("220 265 290 310 430 226 650 356 814 250 1080 380", "#234964"),
                ("163 320 303 396 480 306 670 374 920 316 1080 393", "#10263c"),
            ]
        )
        return f"""<g class="world"><circle cx="540" cy="225" r="204" fill="#10273e" stroke="#4e8097" stroke-dasharray="3 9"/>
        <path d="M280 171 Q240 115 335 105 Q368 20 476 60 Q598 -40 691 78 Q826 68 809 171Z" fill="#355776"/>
        <path d="M280 171 Q314 118 393 138 Q455 61 545 129 Q629 82 706 133 Q759 118 809 171Z" fill="#719bb7"/>
        {hills}<g class="event"><path d="M558 142 L461 258 H532 L492 392 L642 215 H567 L636 142Z" fill="var(--hot)"/>
        <path d="M443 202 H309 L264 246" fill="none" stroke="var(--hot)" stroke-width="3"/>
        {text(162, 261, labels[0], 36, 230, "var(--hot)")}</g></g>"""
    if s.graphic == "signal":
        rows = []
        for i, label in enumerate(labels):
            y = 35 + (i + 0.5) * 380 / n
            ticks = "".join(f'<path d="M{x} {y - 10}v20"/>' for x in range(360, 991, 45))
            rows.append(f'''<g class="step">{text(172, y + 12, label, 39, 310)}
              <g stroke="#51768a" stroke-width="2"><path d="M360 {y}H990"/>{ticks}</g>
              <g class="runner"><circle cx="360" cy="{y}" r="28" fill="var(--hot)" opacity=".2"/>
              <circle cx="360" cy="{y}" r="13" fill="var(--hot)"/></g></g>''')
        return "".join(rows) + '<path class="event" stroke="var(--hot)" stroke-width="4" d="M990 28V420"/>'
    if s.graphic == "bars":
        rows = []
        for i, (label, value) in enumerate(zip(labels, s.values, strict=True)):
            y = 30 + (i + 0.5) * 380 / n
            rows.append(f'''<g>{text(168, y + 11, label, 34, 310)}<rect class="bar" x="345" y="{y - 23}" rx="6"
             width="{500 * value / max(s.values)}" height="46" fill="var(--hot)"/>{text(956, y + 12, f"{value:g}", 38, 180)}</g>''')
        return "".join(rows)
    if s.graphic == "orbit" and [label.casefold() for label in labels] == ["sun", "earth", "moon"]:
        # A lunar eclipse is an alignment, not three unrelated points on a circular path.
        return f"""<g class="world">
        <path fill="#ffbc452b" d="M124 82L540 135V315L124 368Z"/>
        <path fill="#070d1b" d="M540 135L1060 182V268L540 315Z"/>
        <g class="step"><circle cx="124" cy="225" r="110" fill="#ffba391c"/>
        <circle cx="124" cy="225" r="89" fill="var(--hot)"/>{text(124, 407, labels[0], 38, 205)}</g>
        <g class="step"><circle cx="540" cy="225" r="90" fill="#112843" stroke="#5db4c4" stroke-width="6"/>
        <path fill="#4399b8" d="M540 135 A90 90 0 0 0 540 315 Q490 225 540 135Z"/>
        <path fill="#84d5b6" d="M463 191L490 157L502 180L485 205L505 220L490 243L459 223Z"/>
        {text(540, 407, labels[1], 38, 205)}</g>
        <g class="event"><path stroke="#ff7e57" stroke-width="4" fill="none"
        d="M124 170L510 127Q542 123 578 133L926 224 M124 280L510 323Q542 327 578 317L926 226"/>
        <circle cx="946" cy="225" r="62" fill="#ff6b4122"/><circle cx="946" cy="225" r="41" fill="#e8744b"/>
        <circle cx="958" cy="209" r="9" fill="#bc5539"/><circle cx="930" cy="240" r="12" fill="#ca5c37"/>
        {text(946, 407, labels[2], 38, 205)}</g></g>"""
    if s.graphic in ("flow", "orbit"):
        items = []
        for i, label in enumerate(labels):
            angle = 2 * math.pi * i / n
            x, y = (
                (540 + 342 * math.cos(angle), 222 + 158 * math.sin(angle))
                if s.graphic == "orbit"
                else ((i + 0.5) * 1080 / n, 225)
            )
            if s.graphic == "orbit":
                marker = f'<circle cx="{x}" cy="{y}" r="21" fill="var(--hot)"/>'
            else:
                marker = f'<circle cx="{x}" cy="{y}" r="42" fill="#244056"/>' + text(
                    x, y + 12, str(i + 1), 36, 70, "var(--hot)"
                )
            items.append(
                f'<g class="step">{marker}{text(x, y + 86 if y < 340 else y - 58, label, 37, 245)}</g>'
            )
        if s.graphic == "orbit":
            # Dots remain separate so the layout checker can test the actual path, not its bounding box.
            line = (
                "".join(
                    f'<circle cx="{540 + 342 * math.cos(k * math.pi / 60)}" cy="{222 + 158 * math.sin(k * math.pi / 60)}" r="2"/>'
                    for k in range(120)
                )
                + '<circle class="event" cx="540" cy="222" r="39" fill="var(--hot)"/>'
            )
        else:
            line = "".join(
                f'<path d="M{(i + 0.5) * 1080 / n + 54} 225H{(i + 1.5) * 1080 / n - 54}l-14 -10m14 10l-14 10"/>'
                for i in range(n - 1)
            )
        return (
            f'<g fill="none" stroke="#53829a" stroke-width="4" stroke-dasharray="9 8">{line}</g>'
            + "".join(items)
        )
    if not any(c.isdigit() for c in " ".join(labels)):
        return f"""<g class="world"><path stroke="#3c708f" stroke-width="3" fill="none"
        d="M95 104H58V346H95"/><path stroke="#3c708f" stroke-width="3" fill="none"
        d="M985 104H1022V346H985"/>
        <g class="event">{text(540, 266, " · ".join(labels), 130, 866, "var(--hot)")}</g>
        <path class="bar" d="M250 337H830V345H250Z" fill="var(--hot)"/></g>"""
    ticks = "".join(
        f'<path transform="rotate({i * 6} 540 225)" d="M540 15v{20 if i % 5 == 0 else 8}"/>'
        for i in range(60)
    )
    return f"""<g class="dial" stroke="#5087a5" stroke-width="3">{ticks}</g>
    <circle cx="540" cy="225" r="184" class="arc" fill="none" stroke="var(--hot)" stroke-width="5"
      stroke-dasharray="1156" transform="rotate(-90 540 225)"/>
    <g class="event">{text(540, 259, " · ".join(labels), 106, 310, "var(--hot)")}</g>"""


def phrases(words):
    # Minimize reading-speed penalties over the entire sentence, including its tail.
    best = [(0.0, [])]
    for end in range(1, len(words) + 1):
        choices = []
        for start in range(end - 1, max(-1, end - 9), -1):
            group = words[start:end]
            if len(group) > 1 and len(" ".join(w["text"] for w in group)) > 44:
                break
            span = group[-1]["end"] - group[0]["start"]
            cost = 1 + 22 * max(0, 0.43 + 0.23 * len(group) - span) ** 2 + (span - 1.95) ** 2
            cost += 3 * (len(group) == 1) + 0.6 * (not group[-1]["text"].endswith((".", ",", "?", "!")))
            choices.append((best[start][0] + cost, best[start][1] + [group]))
            if group[0]["text"].endswith((".", "!", "?", ";")) and start != end - 1:
                choices.pop()
                break
        best.append(min(choices, key=lambda c: c[0]))
    yield from best[-1][1]


def composition(p, i, cut):
    s = p.scenes[i]
    w, h = p.size
    duration = cut["frames"] / p.fps
    beat = min(cut["beat"] / p.fps, max(0.1, duration - 0.44))
    base, hot = ("#0a1321", "#ffce54") if p.brief.style == "midnight" else ("#071f26", "#65f4c4")
    caption, cues = [], []
    if p.captions:
        for j, group in enumerate(phrases(cut["words"])):
            spans = " ".join(
                f'<span id="w{j}_{k}">{escape(word["text"])}</span>' for k, word in enumerate(group)
            )
            caption.append(f'<div class="caption fit" id="c{j}">{spans}</div>')
            cues.append(
                f'tl.set("#c{j}",{{opacity:1}},{group[0]["start"]}).set("#c{j}",{{opacity:0}},{group[-1]["end"]});'
            )
            for k, word in enumerate(group):
                cues.append(
                    f'tl.set("#w{j}_{k}",{{color:"{hot}"}},{word["start"]}).set("#w{j}_{k}",{{color:"white"}},{word["end"]});'
                )
    motion = {"lock": 1, "push": 1.06, "pull": 0.94}[s.camera]
    entry = {
        "fade": 'tl.from(".stage",{opacity:0,duration:.24},0);',
        "cut": "",
        "wipe": 'tl.from(".stage",{clipPath:"inset(0 100% 0 0)",duration:.32,ease:"power3.out"},0);',
    }[s.transition]
    title = s.title.split()
    title_html = " ".join(f"<span>{escape(t)}</span>" for t in title)
    # Vertical exports reserve space for platform controls and the caption tray.
    safe = (
        ".meta{top:16%;left:12%;right:20%}.head,.art{left:12%;width:68%}"
        ".head{top:20%;font-size:8vmin}.art{top:34%;height:19%}"
        ".caption{top:54%;left:12%;width:59%;font-size:5vmin;line-height:1.1;white-space:normal;text-wrap:balance}"
        ".progress{bottom:35%;left:12%;width:59%}"
        if h > w
        else ""
    )
    return f'''<!doctype html><html><head><meta charset="utf-8"><title>ReelForge</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:{base};font-family:Arial,sans-serif;color:#f6f9ff}}
#root{{--base:{base};--hot:{hot};position:relative;width:{w}px;height:{h}px;overflow:hidden;
background:radial-gradient(ellipse at center,#163047 0%,var(--base) 72%)}}
.stage,.grid{{position:absolute;inset:0}}.grid{{opacity:.13;background-image:radial-gradient(#b1d8ee 1px,transparent 1.6px);background-size:2.5vmin 2.5vmin}}
.meta{{position:absolute;left:6%;right:6%;top:6%;display:flex;justify-content:space-between;font:bold 2.7vmin Consolas,monospace;letter-spacing:.14em;color:var(--hot)}}
.head,.caption{{position:absolute;left:5%;width:90%;text-align:center;white-space:nowrap}}
.head{{top:12%;font-size:9vmin;font-weight:900;letter-spacing:-.032em;word-spacing:.06em;line-height:1.1}}.head span{{display:inline-block}}.head span:last-child{{color:var(--hot)}}
.art{{position:absolute;width:88%;height:51%;left:6%;top:27%;overflow:visible}}
.caption{{font-size:4.2vmin;font-weight:600;top:84%;opacity:0}}.progress{{position:absolute;left:6%;bottom:6%;height:.35vmin;width:88%;background:#355065}}
.progress div{{height:100%;background:var(--hot);transform-origin:left}}
@media(aspect-ratio < 1){{.head{{top:20%;white-space:normal;text-wrap:balance;font-size:10vmin}}.art{{top:32%;height:41%}}.caption{{top:78%;font-size:6vmin}}}}
{safe}</style><script src="assets/gsap.min.js"></script></head><body>
<div id="root" data-composition-id="main" data-width="{w}" data-height="{h}" data-start="0" data-duration="{duration}" data-fps="{p.fps}">
<div class="grid"></div><div id="shot" class="stage clip" data-start="0" data-duration="{duration}" data-track-index="0">
<div class="meta"><span>FIG. {i + 1:02}</span><span>{i + 1:02} / {len(p.scenes):02}</span></div>
<div class="head fit">{title_html}</div><svg class="art" viewBox="0 0 1080 450">{diagram(s)}</svg>
{"".join(caption)}<div class="progress"><div></div></div></div></div>
<script>
const D={duration}, B={beat};
for(const el of document.querySelectorAll('.fit')){{
 let size=parseFloat(getComputedStyle(el).fontSize);
 while(size>8 && (el.scrollWidth>el.clientWidth+1 || el.offsetHeight>({h}*.145)))el.style.fontSize=(--size)+'px';
}}
for(const t of document.querySelectorAll('text')){{const r=t.dataset.fit/t.getComputedTextLength();if(r<1)t.setAttribute('font-size',r*Number(t.getAttribute('font-size')));}}
const tl=gsap.timeline({{paused:true}});
tl.from('.head span',{{opacity:0,y:{h * 0.04},duration:.38,stagger:{{amount:.18}},ease:'power3.out'}},0)
.from('.art',{{opacity:0,y:{h * 0.03},duration:.45,ease:'power2.out'}},.08)
.to('.art',{{scale:{motion},ease:'none',duration:D}},0)
.fromTo('.progress div',{{scaleX:{i / len(p.scenes)}}},{{scaleX:{(i + 1) / len(p.scenes)},duration:D,ease:'none'}},0);
if(document.querySelector('.world'))tl.from('.world',{{scale:.8,transformOrigin:'50% 50%',duration:Math.min(D,1.2),ease:'power2.out'}},0);
if(document.querySelector('.arc'))tl.from('.arc',{{strokeDashoffset:1156,duration:Math.max(.5,B),ease:'none'}},0);
if(document.querySelector('.event'))tl.fromTo('.event',{{scale:.9,opacity:.76,transformOrigin:'50% 50%'}},{{scale:1,opacity:1,duration:.36,ease:'back.out(1.4)'}},B);
if(document.querySelector('.step'))tl.from('.step',{{opacity:0,y:18,duration:.36,stagger:{{amount:Math.min(1.4,D*.3)}}}},.18);
if(document.querySelector('.bar'))tl.from('.bar',{{scaleX:0,transformOrigin:'left center',duration:.55,stagger:.12}},Math.min(B,D*.4));
if(document.querySelector('.dial'))tl.to('.dial',{{rotation:84,transformOrigin:'center',ease:'none',duration:D}},0);
document.querySelectorAll('.runner').forEach((el,k)=>tl.to(el,{{x:630,duration:k===0?.38:Math.max(.45,B-.6),ease:'power1.inOut'}},k===0?.35:.6));
{entry}{"".join(cues)}
window.__timelines=window.__timelines||{{}};window.__timelines.main=tl;tl.seek(0);
</script></body></html>'''


def verify_motion(path, frames):
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        samples = []
        for at in (0.04, 0.38, 0.82):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(at * frames))
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("Undecodable video sample")
            samples.append(cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA))
        if max(cv2.absdiff(samples[0], other).mean() for other in samples[1:]) < 0.5:
            raise RuntimeError("Scene appears frozen")
    finally:
        capture.release()


def render_shots(root, project, cuts, log=print):
    node, cli, gsap = runtime()
    tool = digest([digest(cli), digest(gsap), load(cli.parents[1] / "package.json")["version"], project.fps])
    gpu = None
    clips = []
    for i, cut in enumerate(cuts):
        html = composition(project, i, cut)
        folder = (root / "shots" / digest([tool, html])).resolve()
        out, stamp = folder / "clip.mp4", folder / "verified.json"
        if (
            out.exists()
            and stamp.exists()
            and (folder / "check.json").exists()
            and load(stamp).get("checked")
            and load(stamp)["sha"] == digest(out)
        ):
            log(f"Scene {i + 1}: cache hit")
        else:
            log(f"Scene {i + 1}: HyperFrames")
            scaffold_project(folder, html, "shot")
            (folder / "assets").mkdir(exist_ok=True)
            shutil.copyfile(gsap, folder / "assets/gsap.min.js")
            if gpu is None:
                gpu = probe_encoder("h264_nvenc")["ok"]
            env = dict(
                os.environ,
                PATH=str(Path(node).parent) + os.pathsep + os.environ.get('PATH', ''),
                HYPERFRAMES_NO_AUTO_INSTALL="1",
                DO_NOT_TRACK="1",
                NPM_CONFIG_OFFLINE="true",
                HF_HUB_OFFLINE="1",
                HYPERFRAMES_NO_UPDATE_CHECK="1",
                HYPERFRAMES_NO_TELEMETRY="1",
            )
            check = subprocess.run(
                [node, str(cli), "check", ".", "--json", "--samples", "9"],
                cwd=folder,
                env=env,
                capture_output=True,
                timeout=180,
                encoding="utf-8",
                errors="replace",
            )
            save(folder / "check.log", check.stderr)
            save(folder / "check.json", check.stdout)
            report = json.loads(check.stdout)
            if check.returncode or not report.get("ok") or report.get("browserSkipped", True):
                raise RuntimeError(f"Scene {i + 1}: failed HyperFrames preflight: {folder / 'check.json'}")
            for group in ("layout", "contrast", "craft"):
                if report[group]["warningCount"]:
                    log(f"Scene {i + 1}: {report[group]['warningCount']} {group} advisory findings")
            cmd = [
                node,
                str(cli),
                "render",
                ".",
                "-o",
                str(out),
                "-f",
                str(project.fps),
                "-q",
                "looks",
                "--workers",
                "2",
                "--quiet",
                "--no-best-effort",
            ]
            with get_scheduler().acquire("render"):
                for hardware in [True, False] if gpu else [False]:
                    proc = subprocess.run(
                        cmd + (["--gpu"] if hardware else []),
                        cwd=folder,
                        env=env,
                        capture_output=True,
                        timeout=1800,
                        encoding="utf-8",
                        errors="replace",
                    )
                    save(folder / ("gpu.log" if hardware else "cpu.log"), proc.stdout + proc.stderr)
                    if proc.returncode == 0:
                        gpu = hardware
                        break
                else:
                    raise RuntimeError("HyperFrames render failed, see " + str(folder / "cpu.log"))
            stream = next(x for x in ffprobe(out)["streams"] if x["codec_type"] == "video")
            if (stream["width"], stream["height"]) != project.size or int(stream["nb_frames"]) != cut[
                "frames"
            ]:
                raise RuntimeError(
                    f"Scene {i + 1}: unexpected frame count or dimensions: {stream.get('nb_frames')}"
                )
            verify_motion(out, cut["frames"])
            save(stamp, {"sha": digest(out), "gpu": gpu, "checked": True})
        clips.append(out)
    return clips
