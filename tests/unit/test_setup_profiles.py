"""Profile installer checks; no package downloads or model imports."""
import os
import subprocess

import pytest

from reelforge import local_pack
from scripts import setup


@pytest.mark.parametrize('profile', 'ABC')
def test_profile_isolation_and_extras(profile, tmp_path):
    cmd = setup.sync_command(profile)
    assert '--frozen' in cmd and ('desktop' in cmd or {'web', 'whisper'} <= set(cmd))
    full = setup.sys.platform != 'darwin' or setup.platform.machine() == 'arm64'
    assert ('align' in cmd) == (profile != 'A' and full)
    assert ('diarize' in cmd) == (profile == 'C' and full)
    assert 'asr' not in cmd  # Desktop already includes faster-whisper.
    assert setup.environment(profile, tmp_path).is_relative_to(tmp_path)
    assert setup.environment(profile, tmp_path) != tmp_path / '.venv'
    assert len({setup.environment(p, tmp_path) for p in 'ABC'}) == 3


@pytest.mark.parametrize('platform,exe', [('win32', 'Scripts/python.exe'),
                                          ('linux', 'bin/python'), ('darwin', 'bin/python')])
def test_portable_profiles(tmp_path, platform, exe):
    assert setup.python_exe(tmp_path, platform) == tmp_path / exe
    for profile in 'ABC':
        cmd = setup.sync_command(profile, platform)
        assert ('parakeet' in cmd) == (profile != 'A')
        assert ('desktop' in cmd) == (platform != 'linux')
        if platform == 'linux':
            assert 'web' in cmd and 'whisper' in cmd


def test_first_full_install_has_a_verified_fallback(tmp_path, monkeypatch):
    calls = []

    def provision(profile, root):
        calls.append(profile)
        if profile != 'A':
            raise RuntimeError('optional dependency missing')

    monkeypatch.setattr(setup, 'provision', provision)
    with pytest.raises(RuntimeError, match='optional dependency'):
        setup.install('C', tmp_path)
    assert calls == ['A', 'C'] and setup.selected(tmp_path) == 'A'


def test_failed_repair_does_not_switch_profile(tmp_path, monkeypatch):
    setup.remember('A', tmp_path)
    monkeypatch.setattr(setup, 'provision', lambda *args: (_ for _ in ()).throw(RuntimeError('failed')))
    with pytest.raises(RuntimeError, match='failed'):
        setup.install('B', tmp_path)
    assert setup.selected(tmp_path) == 'A'
    with pytest.raises(ValueError):
        setup.remember('../unsafe', tmp_path)


def test_bad_digest_preserves_previous_file(tmp_path):
    target = tmp_path / 'weights'
    target.write_bytes(b'old')
    with pytest.raises(ValueError, match='digest'):
        setup.save_verified(target, b'new', '0' * 64)
    assert target.read_bytes() == b'old'


def test_runtime_uses_explicit_pack_and_preserves_settings(tmp_path, monkeypatch):
    monkeypatch.setenv('REELFORGE_LLM_URL', 'http://localhost:9000/v1')
    monkeypatch.setenv('REELFORGE_ASR_BACKEND', 'custom')
    config = setup.runtime_env('B', tmp_path)
    assert config['REELFORGE_ASR_BACKEND'] == 'custom'
    assert config['REELFORGE_LLM_URL'] == 'http://localhost:9000/v1'
    monkeypatch.setenv('REELFORGE_LOCAL_PACK', config['REELFORGE_LOCAL_PACK'])
    root = local_pack.pack()
    assert root and root.is_relative_to(tmp_path)
    exe = 'python/python.exe' if os.name == 'nt' else 'python/bin/python'
    assert local_pack.speech_python(root) == root / exe
    monkeypatch.setattr(local_pack.sys, 'frozen', True, raising=False)
    assert local_pack.pack() != root


@pytest.mark.skipif(os.name == 'nt', reason='macOS shell entry points')
def test_source_setup_command_files():
    for action in ['Setup', 'Start', 'Repair']:
        path = setup.ROOT / f'{action} ReelForge.command'
        assert os.access(path, os.X_OK)
        subprocess.run(['/bin/bash', '-n', str(path)], check=True)


def test_menu_switch_repair_and_quit(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, 'ROOT', tmp_path)
    choices = iter(['bad choice', 'b', 'c', 'q'])
    monkeypatch.setattr('builtins.input', lambda _: next(choices))
    installs = []
    monkeypatch.setattr(setup, 'provision', lambda p, root: installs.append(p))
    for action in ['setup', 'repair', 'setup', 'setup']:
        assert setup.main([action, '--no-launch']) == 0
    assert installs == ['A', 'B', 'B', 'C']
    assert setup.selected(tmp_path) == 'C'


def test_preview_never_installs(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, 'ROOT', tmp_path)
    monkeypatch.setattr(setup, 'provision', lambda *a: pytest.fail('unexpected install'))
    for profile in 'ABC':
        assert setup.main(['setup', '--profile', profile, '--dry-run']) == 0
    assert not list(tmp_path.iterdir())
