import pytest

from reelforge import package


def test_windows_installer_rejects_unknown_build_id(tmp_path, monkeypatch):
    iss = tmp_path / "packaging" / "windows" / "reelforge.iss"
    iss.parent.mkdir(parents=True)
    iss.write_text("")
    stage = tmp_path / "stage"
    stage.mkdir()
    dist = tmp_path / "dist"
    monkeypatch.setattr(package, "ROOT", tmp_path)
    monkeypatch.setattr(package, "DIST", dist)
    monkeypatch.setattr(package.shutil, "which", lambda _: pytest.fail("which"))
    monkeypatch.setattr(package, "run", lambda *a, **kw: pytest.fail("run"))
    with pytest.raises(package.PackageError, match="Git on PATH"):
        package.make_windows_installer(stage)
    assert not dist.exists()
