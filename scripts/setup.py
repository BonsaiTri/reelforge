"""Shared source checkout installer. Only setup/repair may provision software."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILES = {
    'A': 'Lightweight — desktop, captions, Whisper base, FFmpeg, Chrome and HyperFrames',
    'B': 'Full local AI — A + Parakeet, Ming narration, alignment, auto-reframe and noise suppression',
    'C': 'Maximum — B + Whisper small, WhisperX and diarization libraries',
}
MING = 'c88c023ea6ccc08fd1e7a1d289cb6246c21deff1'
MING_MODEL = 'ffd36ab5764c39c7e5565dfed66a3aeeced58ab9'
HF_VERSION = '0.10.55'


def environment(profile, root):
    if profile not in PROFILES:
        raise ValueError('Choose A, B or C')
    return root / '.venv-reelforge' / profile


def selected(root):
    state = root / '.venv-reelforge/profile'
    if not state.is_file():
        return None
    value = state.read_text().strip()
    return value if value in PROFILES else None


def remember(profile, root):
    state = environment(profile, root).parent / 'profile'
    state.parent.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=state.parent, mode='w', delete=False) as tmp:
        tmp.write(profile + '\n')
    Path(tmp.name).replace(state)


def python_exe(venv, host=sys.platform):
    return venv / ('Scripts/python.exe' if host == 'win32' else 'bin/python')


def sync_command(profile, host=sys.platform):
    # DeepFilterLib 0.5.6 ships Apple Silicon wheels for 3.11 but not 3.12.
    extras = ['web', 'whisper'] if host == 'linux' else ['desktop']
    if profile in ('B', 'C'):
        extras.append('parakeet')
        if host != 'darwin' or platform.machine() == 'arm64':
            extras.extend(['align', 'clean', 'reframe'])
    if profile == 'C' and 'align' in extras:
        extras.append('diarize')
    return ['uv', 'sync', '--frozen', '--python', '3.11', *[v for x in extras for v in ('--extra', x)]]


def chrome():
    for name in ('PUPPETEER_EXECUTABLE_PATH', 'HYPERFRAMES_CHROME', 'CHROME_PATH'):
        if os.getenv(name) and Path(os.environ[name]).is_file():
            return Path(os.environ[name])
    for name in ('google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser', 'chrome'):
        if path := shutil.which(name):
            return Path(path)
    for key in ('PROGRAMFILES', 'PROGRAMFILES(X86)', 'LOCALAPPDATA'):
        if os.getenv(key):
            path = Path(os.environ[key]) / 'Google/Chrome/Application/chrome.exe'
            if path.is_file():
                return path
    for base in (Path('/Applications'), Path.home() / 'Applications'):
        for app in ('Google Chrome', 'Chromium'):
            path = base / f'{app}.app/Contents/MacOS/{app}'
            if path.is_file():
                return path
    return None


def runtime_env(profile, root):
    env = os.environ.copy()
    runtime = environment(profile, root).parent / 'runtime'
    pkg = runtime / 'hyperframes-pkg/node_modules/hyperframes'
    env.setdefault('REELFORGE_MOTION_HYPERFRAMES_DIR', str(pkg))
    env['PATH'] = os.pathsep.join([str(python_exe(environment(profile, root)).parent),
                                  str(pkg.parent / '.bin'), env['PATH']])
    if profile != 'A':
        env['REELFORGE_LOCAL_PACK'] = str(runtime / 'local')
    browser = chrome()
    if browser:
        for key in ('PUPPETEER_EXECUTABLE_PATH', 'HYPERFRAMES_CHROME', 'CHROME_PATH'):
            env.setdefault(key, str(browser))
    return env


def save_verified(path, data, expected):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f'Unexpected digest for {path.name}; previous file retained')
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    Path(tmp.name).replace(path)


def fetch(url):
    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read()


def valid(path, digest):
    if not path.is_file():
        return False
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() == digest


def local_assets(root, pack, cache):
    from huggingface_hub import hf_hub_download

    from reelforge.engine.reframe import YOLO_WEIGHTS_URL

    pins = json.loads((root / 'packaging/windows/local-models.json').read_text())
    archive = None
    for name, digest in pins.items():
        path = pack / name
        if valid(path, digest):
            continue
        print('Installing', name, flush=True)
        if name.startswith('ming/'):
            args = dict(repo_id='inclusionAI/Ming-3.0-tts-0.5B', revision=MING_MODEL,
                        filename=path.name, cache_dir=cache)
            source = Path(hf_hub_download(**args))
            if not valid(source, digest):
                source = Path(hf_hub_download(**args, force_download=True))
            if not valid(source, digest):
                raise ValueError(f'Unexpected digest: {name}')
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                staged = Path(tmp) / 'weight'
                shutil.copyfile(source, staged)
                staged.replace(path)
        elif name.startswith('DeepFilterNet3/'):
            if archive is None:
                url = 'https://raw.githubusercontent.com/Rikorose/DeepFilterNet/main/models/DeepFilterNet3.zip'
                archive = zipfile.ZipFile(io.BytesIO(fetch(url)))
            member = next((key for key in archive.namelist() if key.endswith(name)), None)
            if not member:
                raise ValueError(f'Missing archive member {name}')
            save_verified(path, archive.read(member), digest)
        elif name == 'yolov8n.pt':
            save_verified(path, fetch(YOLO_WEIGHTS_URL), digest)
    shutil.copyfile(root / 'packaging/windows/local-models.json', pack / 'models.json')


def models(profile, root):
    from huggingface_hub import snapshot_download

    from reelforge.config import default_hf_cache
    from reelforge.engine.alignment import DEFAULT_ALIGNMENT_MODEL

    cache = default_hf_cache()
    repos = ['Systran/faster-whisper-base']
    if 'align' in sync_command(profile):
        repos.append(DEFAULT_ALIGNMENT_MODEL)
    if profile == 'C':
        repos.append('Systran/faster-whisper-small')
    for repo in repos:
        print('Provisioning', repo, flush=True)
        patterns = ['*.json', '*.txt', '*.model', 'model*.safetensors', 'tokenizer.*']
        if repo.startswith('Systran/'):
            patterns.append('model.bin')
        folder = Path(snapshot_download(repo, cache_dir=cache, allow_patterns=patterns))
        weight = 'model.bin' if repo.startswith('Systran/') else 'model.safetensors'
        if not (folder / 'config.json').is_file() or not (folder / weight).is_file():
            raise RuntimeError(f'Incomplete snapshot: {repo}')
    if 'align' in sync_command(profile):
        local_assets(root, Path(os.environ['REELFORGE_LOCAL_PACK']), cache)
    if profile != 'A':
        from reelforge.model_store import provision as install_model

        for key in (['parakeet', 'sortformer'] if profile == 'C' else ['parakeet']):
            print('Provisioning', key, flush=True)
            try:
                install_model(key, setup=True)
            except Exception as exc:
                print(f'Optional {key} unavailable ({type(exc).__name__}); Whisper remains available.')


def run(*args, **kwargs):
    subprocess.run(args, check=True, **kwargs)


def setup_ming(root, pack):
    ming = pack / 'ming'
    src = ming / 'src'
    ming.mkdir(exist_ok=True, parents=True)
    if not (src / 'ming_tts.py').is_file() or not (src / '.revision').is_file() or (
        src / '.revision'
    ).read_text() != MING:
        with tempfile.TemporaryDirectory(dir=ming) as temp:
            run('git', 'init', '-q', temp)
            url = 'https://github.com/inclusionAI/Ming-3.0-tts.git'
            run('git', '-C', temp, 'fetch', '--depth=1', url, MING)
            run('git', '-C', temp, 'checkout', '--detach', MING)
            shutil.copytree(temp, src, dirs_exist_ok=True, ignore=shutil.ignore_patterns('.git'))
            (src / '.revision').write_text(MING)
    exe = python_exe(ming / 'python')
    if not exe.exists():
        run('uv', 'venv', '--python', '3.12', ming / 'python')
    # Reuse the isolated speech pins, filtering Windows-only packages on Unix.
    pins = (root / 'packaging/windows/ming-cpu.txt').read_text().splitlines()
    if os.name != 'nt':
        pins = [p for p in pins if not p.startswith('win32_setctime')]
    run('uv', 'pip', 'install', '--python', exe, *pins)
    shutil.copyfile(root / 'tools/ming_local_server.py', ming / 'server.py')
    run(exe, '-I', '-c', 'import torch, torchaudio, onnxruntime, transformers, soundfile')


def tools(profile):
    if sys.platform not in ('win32', 'darwin', 'linux'):
        raise RuntimeError('Supported hosts: Windows, macOS and Linux.')
    if profile != 'A' and 'align' not in sync_command(profile):
        print('No compatible PyTorch stack: skipping alignment, Ming, enhancement and diarization.')

    def install_tool(name):
        if sys.platform != 'darwin':
            raise RuntimeError(f'Install {name} and add it to PATH. See docs/SETUP.md.')
        if not shutil.which('brew'):
            raise RuntimeError(f'Install Homebrew from https://brew.sh to provision {name}.')
        run('brew', 'install', name)
        prefix = subprocess.check_output(['brew', '--prefix', name], text=True).strip()
        os.environ['PATH'] = prefix + '/bin:' + os.environ['PATH']

    def has_captions():
        if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
            return False
        filters = subprocess.check_output(['ffmpeg', '-hide_banner', '-filters'], text=True)
        return any(line.split()[1:2] == ['ass'] for line in filters.splitlines())

    if not has_captions():
        install_tool('ffmpeg-full')
        if not has_captions():
            raise RuntimeError('FFmpeg needs the libass subtitle filter.')
    if not shutil.which('node') or not shutil.which('npm') or not node_ok():
        install_tool('node@22')
    if not chrome() and sys.platform == 'darwin' and shutil.which('brew'):
        run('brew', 'install', '--cask', 'google-chrome')
    if not chrome() or not node_ok():
        raise RuntimeError('Chrome and Node.js 22.19+ are required.')
    if 'align' in sync_command(profile):
        run('git', '--version')


def node_ok():
    version = subprocess.check_output(['node', '--version'], text=True).strip().lstrip('v')
    return tuple(map(int, version.split('.'))) >= (22, 19, 0)


def provision(profile, root):
    tools(profile)
    target = environment(profile, root)
    env = runtime_env(profile, root)
    env['UV_PROJECT_ENVIRONMENT'] = str(target)
    env.pop('VIRTUAL_ENV', None)
    run(*sync_command(profile), env=env, cwd=root)
    python = python_exe(target)
    pkg = target.parent / 'runtime/hyperframes-pkg'
    pkg.mkdir(parents=True, exist_ok=True)
    run(shutil.which('npm') or 'npm', 'install', '--prefix', pkg, '--no-audit', '--no-fund', '--save-exact',
        'hyperframes@' + HF_VERSION, env={**env, 'PUPPETEER_SKIP_DOWNLOAD': 'true'})
    if 'align' in sync_command(profile):
        setup_ming(root, Path(env['REELFORGE_LOCAL_PACK']))
    run(python, '-m', 'scripts.setup', 'models', '--profile', profile, cwd=root, env=env)
    run(python, '-m', 'scripts.setup', 'verify', '--profile', profile, cwd=root, env=env)


def verify(profile):
    from reelforge.config import default_hf_cache
    from reelforge.studio.motion import runtime
    from reelforge.web.setup import profile as checks

    run('ffprobe', '-version', stdout=subprocess.DEVNULL)
    node, cli, _ = runtime()
    run(node, cli, '--version')
    run(sys.executable, '-c', 'import fastapi, faster_whisper, av')
    from faster_whisper import WhisperModel
    WhisperModel('base', device='cpu', compute_type='int8', local_files_only=True,
                 download_root=str(default_hf_cache()))
    if 'align' in sync_command(profile):
        run(sys.executable, '-c', 'import torch, transformers, ultralytics, df.enhance')
    if 'diarize' in sync_command(profile):
        run(sys.executable, '-c', 'import whisperx')
    with tempfile.TemporaryDirectory() as tmp:
        rows = checks(Path(tmp))['checks']
    for row in rows:
        print('Detected:' if row['detected'] else 'Not detected:', row['name'], '—', row['detail'])
    required = {'Workspace', 'Studio renderer', 'Chrome'}
    if 'align' in sync_command(profile):
        required.update(['Auto-reframe', 'Noise suppression', 'Local narration',
                         'Alignment code', 'Alignment weights'])
    missing = [r['name'] for r in rows if r['name'] in required and not r['detected']]
    if missing:
        raise RuntimeError('Missing: ' + ', '.join(missing))


def install(profile, root):
    # A separate verified core survives a failed optional wheel or model download.
    # Never change an existing selection until the requested profile verifies.
    if profile != 'A' and selected(root) is None:
        print('Checking the lightweight fallback before installing optional engines.')
        provision('A', root)
        remember('A', root)
    try:
        provision(profile, root)
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError):
        if selected(root) and selected(root) != profile:
            print(f'Profile {profile} incomplete. Start still uses profile {selected(root)}.')
        raise
    remember(profile, root)


def start(profile, root):
    env = runtime_env(profile, root)
    python = python_exe(environment(profile, root))
    if not python.is_file():
        raise RuntimeError('Run the setup launcher first.')
    # Use a running loopback LM Studio only if no planner has already been chosen.
    probe = 'from reelforge.config import FeatureSettings; print(FeatureSettings.from_env().llm_url or "")'
    configured = subprocess.check_output([python, '-c', probe], cwd=root, env=env, text=True).strip()
    if not configured and profile != 'A':
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open('http://127.0.0.1:1234/v1/models', timeout=2) as response:
                if json.load(response).get('data'):
                    env['REELFORGE_LLM_URL'] = 'http://127.0.0.1:1234/v1'
        except (OSError, ValueError, AttributeError):
            pass
        if not env.get('REELFORGE_LLM_URL'):
            print('No planner found. Start LM Studio with a loaded model, or use manual mode.')
    print(f'Starting ReelForge {profile}. Stop from the dashboard before closing Terminal.', flush=True)
    os.chdir(root)
    os.execve(python, [str(python), '-m', 'reelforge.desktop'], env)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['setup', 'repair', 'start', 'models', 'verify'])
    parser.add_argument('--profile', type=str.upper, choices=PROFILES)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--no-launch', action='store_true')
    args = parser.parse_args(argv)
    choice = args.profile or (selected(ROOT) if args.action != 'setup' else None)
    if not choice:
        if args.action != 'setup':
            raise RuntimeError('No installed profile. Run the setup launcher first.')
        print('\nReelForge · Choose a profile\n')
        for key, label in PROFILES.items():
            print(f'  {key}   {label}')
        print('\nDownloads software and model weights. Some features depend on available hardware.\n'
              'B and C require several GB. Gated models need separate access.\n'
              'Planning uses your own local model server. No account settings will be changed.')
        while choice not in PROFILES:
            choice = input('Select A, B, C or Q to quit: ').strip().upper()
            if choice == 'Q':
                return 0
    print(f'{choice} — {PROFILES[choice]}', flush=True)
    if args.dry_run:
        print(' '.join(sync_command(choice)), '\nEnvironment:', environment(choice, ROOT))
        return 0
    if args.action == 'models':
        models(choice, ROOT)
    elif args.action == 'verify':
        verify(choice)
    else:
        if args.action != 'start':
            install(choice, ROOT)
            print('Setup verified. Profile saved:', choice)
            if choice == 'C':
                print('Sortformer needs no token. Pyannote requires authorized weights and HF_TOKEN.')
        if not args.no_launch:
            start(choice, ROOT)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (EOFError, KeyboardInterrupt):
        raise SystemExit('Cancelled.') from None
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f'ReelForge: {exc}\nSee docs/SETUP.md and retry Setup.') from None
