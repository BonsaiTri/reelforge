from reelforge import doctor as d


def test_workflows(tmp_path, monkeypatch):
    checks = [d.Check(k, d.OK, "stub") for k in ("ffmpeg", "ffprobe", "libass", "asr", "llm")]
    checks.append(d.Check("disk", d.DEGRADED, "stub"))
    checks.append(d.Check("tts", d.MISSING, "stub"))
    monkeypatch.setattr(d, "check_ffmpeg", lambda: checks[:3])
    monkeypatch.setattr(d, "check_asr", lambda: checks[3:5])
    monkeypatch.setattr(d, "check_llm", lambda: d.Check("llm", d.OK, "stub"))
    monkeypatch.setattr(d, "check_tts", lambda: d.Check("tts", d.MISSING, "stub"))
    monkeypatch.setattr(d, "check_hyperframes", lambda: d.Check("hyperframes", d.OK, "stub"))
    monkeypatch.setattr(d, "check_ui", lambda: [])
    monkeypatch.setattr(d, "check_disk", lambda w=None: d.Check("disk", d.DEGRADED, "stub"))
    wf = d.report(work_dir=tmp_path)["workflows"]
    assert wf["motion_render"] == {"ready": False, "missing": ["tts"], "degraded": ["disk"]}
    assert wf["motion_plan"] == {"ready": True, "missing": [], "degraded": ["disk"]}
    assert wf["forge"] == wf["motion_plan"]
