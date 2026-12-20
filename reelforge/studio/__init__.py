"""Editable production contract. No model or renderer starts on import."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from ..engine.cache import _replace_retry


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)


Line = Annotated[str, StringConstraints(min_length=1, max_length=250)]
Label = Annotated[str, StringConstraints(min_length=1, max_length=18)]


class Brief(Record):
    topic: str = Field(min_length=1, max_length=500)
    audience: str = Field(default="curious adults", max_length=100)
    seconds: int = Field(default=24, ge=5, le=180)
    notes: str = Field(default="", max_length=6000)
    script: list[Line] = Field(default_factory=list, max_length=24)
    style: Literal["midnight", "marine"] = "midnight"


class Script(Record):
    lines: list[Line] = Field(min_length=1, max_length=24)


class Direction(Record):
    title: str = Field(min_length=1, max_length=34)
    graphic: Literal["signal", "orbit", "flow", "bars", "type", "storm"]
    labels: list[Label] = Field(min_length=1, max_length=4)
    values: list[Annotated[float, Field(ge=0, le=1e9)]] = Field(max_length=4)
    anchor: str = Field(min_length=1, max_length=40)
    camera: Literal["push", "pull", "lock"]
    transition: Literal["wipe", "cut", "fade"]
    sound: Literal["pulse", "tick", "rush", "none"]

    @model_validator(mode="after")
    def chart(self):
        if self.graphic == "bars" and (len(self.values) != len(self.labels) or not any(self.values)):
            raise ValueError("bars require one value per label and a positive maximum")
        return self


class Scene(Direction):
    narration: Line
    pronunciation: str = Field(default="", max_length=250)
    pause: float = Field(default=0.32, ge=0.1, le=2)
    rate: float = Field(default=1.0, ge=0.8, le=1.25)
    take: int = Field(default=0, ge=0)


class Project(Record):
    version: Literal[1] = 1
    brief: Brief
    scenes: list[Scene] = Field(min_length=1, max_length=24)
    aspect: Literal["16:9", "9:16", "1:1"] = "16:9"
    resolution: Literal[540, 1080, 1440, 2160] = 1080
    fps: Literal[24, 25, 30, 50, 60] = 30
    format: Literal["mp4", "mov"] = "mp4"
    music: Literal["drift", "clock", "off"] = "drift"
    music_gain: float = Field(default=0.16, ge=0, le=0.5)
    fx_gain: float = Field(default=0.22, ge=0, le=0.6)
    captions: bool = True
    voice: str = Field(default="builtin", pattern=r"^[a-zA-Z0-9_-]{1,48}$")

    @property
    def size(self):
        h = self.resolution
        w = h * 16 // 9
        return {"16:9": (w, h), "9:16": (h, w), "1:1": (h, h)}[self.aspect]


def digest(data):
    if isinstance(data, Path):
        h = hashlib.sha256()
        with data.open("rb") as f:
            for block in iter(lambda: f.read(1048576), b""):
                h.update(block)
        return h.hexdigest()
    if not isinstance(data, bytes):
        data = json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def save(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(uuid4().hex + ".tmp")
    try:
        if isinstance(data, BaseModel):
            data = data.model_dump()
        if not isinstance(data, str):
            data = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
        temp.write_text(data, encoding="utf-8")
        _replace_retry(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))
