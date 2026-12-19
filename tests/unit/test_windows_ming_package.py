import hashlib
from pathlib import Path

import reelforge.package as package


def test_make_windows_installer_stages_ming_tools(tmp_path, monkeypatch):
    root = tmp_path / "src"
    (root / "packaging" / "windows").mkdir(parents=True)
    (root / "packaging" / "windows" / "reelforge.iss").write_text("; iss")
    tools_src = root / "tools"
    tools_src.mkdir()
    (tools_src / "ming_local_server.py").write_text("# ming server")
    (tools_src / "start_reelforge_with_ming.ps1").write_text("# start script")
    (tools_src / "decoy.txt").write_text("not staged")
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    dist = tmp_path / "dist"
    dist.mkdir()
    monkeypatch.setattr(package, "ROOT", root)
    monkeypatch.setattr(package, "DIST", dist)
    monkeypatch.setattr(package, "_windows_build_id", lambda _exe: package.VERSION + "+aabbccddeeff")
    monkeypatch.setattr(package.shutil, "which", lambda _: "ISCC.exe")
    build_id = package.VERSION + "+aabbccddeeff"
    expected = dist / f"ReelForge-Setup-{build_id}.exe"

    def fake_run(argv):
        src_dir = Path(next(a.split("=", 1)[1] for a in argv if "/DSourceDir=" in a))
        staged = sorted(p.name for p in (src_dir / "tools").iterdir())
        assert staged == ["ming_local_server.py", "start_reelforge_with_ming.ps1"]
        expected.write_bytes(b"test")

    monkeypatch.setattr(package, "run", fake_run)
    result = package.make_windows_installer(bundle)
    assert result == expected
    sidecar = expected.with_suffix(".exe.sha256")
    content = sidecar.read_text(encoding="ascii")
    assert content == f"{hashlib.sha256(b'test').hexdigest()}  {expected.name}\n"
