"""Build the offline Windows pack from explicitly supplied, pinned model files.

Run with a clean CPython 3.12.13 (Windows x64, python-build-standalone).
This is a builder step, never executed by Setup or on dashboard launch.
"""

import argparse
import hashlib
import io
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "packaging/windows"
MING = "c88c023ea6ccc08fd1e7a1d289cb6246c21deff1"


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def stage(args):
    if sys.platform != "win32" or sys.version_info[:3] != (3, 12, 13) or sys.maxsize < 2**32:
        raise RuntimeError("Build with Windows x64 CPython 3.12.13")
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((SPEC / "local-models.json").read_text())
    for name, digest in manifest.items():
        if name.startswith("ming/model/"):
            source = args.model / Path(name).name
        elif name.startswith("DeepFilterNet3/"):
            source = args.denoise / name.split("/", 1)[1]
        else:
            source = args.yolo
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if sha(target) != digest:
            raise ValueError(f"Unexpected model digest: {name}")
    # Read blobs from the pinned tree only, never user WAVs, Git config or prompt caches.
    data = subprocess.check_output(
        [
            "git",
            "-C",
            str(args.upstream),
            "archive",
            "--format=zip",
            MING,
            "LICENSE",
            "LEGAL.md",
            "audio_tokenizer",
            "fm",
            "frontend",
            "ming_tts.py",
            "modeling_bailingmm.py",
            "configuration_bailingmm.py",
            "spkemb_extractor.py",
            "prompt_contract.py",
            "tts_tasks.py",
        ]
    )
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name in z.namelist():
            if name.endswith(".py") or name in ("LICENSE", "LEGAL.md"):
                z.extract(name, dest / "ming/src")
    py = dest / "ming/python"
    py.mkdir()
    base = Path(sys.base_prefix)
    for name in [
        "LICENSE.txt",
        "python.exe",
        "python312.dll",
        "python3.dll",
        "vcruntime140.dll",
        "vcruntime140_1.dll",
    ]:
        shutil.copyfile(base / name, py / name)
    for name in ["DLLs", "Lib"]:
        shutil.copytree(
            base / name,
            py / name,
            ignore=shutil.ignore_patterns(
                "__pycache__", "*.pyc", "site-packages", "test", "tests", "idlelib", "ensurepip", "turtledemo"
            ),
        )
    (py / "python312._pth").write_text(".\nDLLs\nLib\nLib/site-packages\n", encoding="ascii")
    site = py / "Lib/site-packages"
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            sys.executable,
            "--target",
            str(site),
            "--link-mode",
            "copy",
            "--no-deps",
            "--only-binary=:all:",
            "-r",
            str(SPEC / "ming-cpu.txt"),
            *(["--offline"] if args.offline else []),
        ],
        check=True,
    )
    # uv-generated console wrappers embed the builder's absolute interpreter path.
    # None of the worker's imports need these tools or C++ extension headers.
    for folder in [site / 'bin', site / 'torch/include']:
        if folder.exists():
            shutil.rmtree(folder)
    for pattern in ["*.dist-info/direct_url.json", "*.dist-info/uv_cache.json", "torch/lib/*.lib"]:
        for p in site.glob(pattern):
            p.unlink()
    shutil.copyfile(ROOT / "tools/ming_local_server.py", dest / "ming/server.py")
    shutil.copyfile(SPEC / "ming-cpu.txt", dest / "ming/requirements.txt")
    (dest / "models.json").write_text(json.dumps({"ming": MING, "weights": manifest}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ["upstream", "model", "yolo", "denoise", "output"]:
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument("--offline", action="store_true")
    stage(p.parse_args())
