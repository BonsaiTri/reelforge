"""Studio progress metadata, independent of the CLI and status storage."""

from __future__ import annotations

from typing import Literal

Stage = Literal["Preflight", "Planning", "Retry backoff", "Narration", "Rendering", "Audio", "Validation"]


class Progress(str):
    """A string for existing log callbacks, with explicit stage and (current, total) for status consumers."""

    stage: Stage
    step: tuple[int, int] | None
    public_message: str

    def __new__(
        cls,
        stage: Stage,
        message: str,
        *,
        step: tuple[int, int] | None = None,
        public_message: str | None = None,
    ) -> Progress:
        progress = super().__new__(cls, message)
        progress.stage = stage
        progress.step = step
        progress.public_message = message if public_message is None else public_message
        return progress
