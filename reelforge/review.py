"""Editable proposals over a saved Studio board or footage EDL, never over a render."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, StrictBool

from . import edl
from .duration import DurationPolicy, evaluate
from .studio import Project, Record, Scene, digest, load, save


class ReviewConflict(Exception):
    """The proposal changed or the selection is locked."""


class ReviewAction(Record):
    revision: str
    action: Literal['edit', 'accept', 'unaccept', 'lock', 'unlock', 'regenerate']
    indices: list[Annotated[int, Field(strict=True, ge=0)]] = Field(min_length=1)
    changes: dict | None = None


class Cut(Record):
    start: float = Field(strict=True, ge=0)
    end: float = Field(strict=True, gt=0)
    why: str = Field(max_length=400)


class Item(Record):
    value: Scene | Cut
    accepted: StrictBool = False
    locked: StrictBool = False


class Sidecar(Record):
    version: Literal[1] = 1
    base: str
    sequence: int = Field(default=0, ge=0, strict=True)
    items: list[Item]


@dataclass
class Review:
    original: Project | edl.Edl
    path: Path
    data: Sidecar
    policy: DurationPolicy | None = None

    @classmethod
    def open(cls, source: Path, *, studio: bool, policy: DurationPolicy | None = None) -> Review:
        raw = load(source)
        base = digest(raw)
        if studio:
            original = Project.model_validate(raw)
            items = [Item(value=scene) for scene in original.scenes]
        else:
            original = edl.from_obj(raw)
            items = [Item(value=Cut(start=c.start, end=c.end, why=c.why)) for c in original.clips]
        path = source.with_suffix('.review.json')
        if path.is_symlink():
            raise ValueError('Unsafe review file')
        state = Sidecar(base=base, items=items)
        if path.exists():
            stored = Sidecar.model_validate(load(path), strict=True)
            if stored.base == base:
                if len(stored.items) != len(items):
                    raise ValueError('Invalid item count')
                state = stored
            elif studio:
                # A legacy save/export can adopt a reviewed board. Carry marks only
                # for identical scenes in the same slot, never replay stale edits.
                for index, (old, new) in enumerate(zip(stored.items, items, strict=False)):
                    if old.value == new.value:
                        state.items[index] = old
        result = cls(original, path, state, policy)
        result.document()  # Validate the complete on-disk proposal before using it.
        return result

    @property
    def revision(self) -> str:
        return digest([self.data.model_dump(), asdict(self.policy) if self.policy else None])

    def document(self) -> dict:
        """Reconstruct from immutable source metadata, not provider or browser input."""
        original = self.original
        if isinstance(original, Project):
            board = original.model_dump()
            board['scenes'] = [item.value.model_dump() for item in self.data.items]
            return Project.model_validate(board, strict=True).model_dump()
        doc = json.loads(original.to_json())
        duration = float(original.source.get('duration') or 0)
        if not 0 < duration < float('inf'):
            raise ValueError('Missing source duration')
        for clip, item in zip(doc['clips'], self.data.items, strict=True):
            cut = item.value
            if not isinstance(cut, Cut) or cut.end > duration:
                raise ValueError('Outside source bounds')
            if (cut.start, cut.end) != (clip['start'], clip['end']):
                clip.update(text='', score=0.0)
            clip.update(cut.model_dump())
        result = edl.from_obj(doc)
        if self.policy and not evaluate(result.duration, self.policy).within_tolerance:
            raise ValueError('Outside duration budget')
        return json.loads(result.to_json())

    def response(self) -> dict:
        doc = self.document()
        studio = isinstance(self.original, Project)
        items = []
        for index, item in enumerate(self.data.items):
            warnings = []
            if studio:
                value = doc['scenes'][index]
                brief = doc['brief']
                source = brief['notes'] or brief['topic']
                if index < len(brief['script']):
                    source = '\n'.join([source, brief['script'][index]])
                reason = f"{value['graphic'].title()} reveal on “{value['anchor']}”"
                if value['anchor'].casefold() not in value['narration'].casefold():
                    warnings.append('Reveal word not found in narration.')
                if not brief['notes'] and not brief['script']:
                    warnings.append('No supplied evidence. Verify the narration.')
            else:
                value = doc['clips'][index]
                source = f"{value['start']:.3f}–{value['end']:.3f}s"
                reason = value['why'] or doc['rationale']
                if not reason:
                    warnings.append('No reason supplied. Check the source range.')
            items.append(dict(index=index, accepted=item.accepted, locked=item.locked,
                              warnings=warnings, reason=reason, source=source, value=value))
        return dict(version=1, revision=self.revision, kind='studio' if studio else 'footage',
                    items=items, **{'project' if studio else 'edl': doc})

    def selection(self, request: ReviewAction) -> list[int]:
        if request.revision != self.revision:
            raise ReviewConflict('Review changed. Reopen before editing.')
        indices = request.indices
        if len(set(indices)) != len(indices) or max(indices) >= len(self.data.items):
            raise ValueError('Invalid selection')
        if request.action == 'edit':
            if len(indices) != 1 or not request.changes:
                raise ValueError('Choose one item to edit')
        elif request.changes is not None:
            raise ValueError('Changes require an edit')
        if request.action in ('edit', 'regenerate'):
            indices = [i for i in indices if not self.data.items[i].locked]
            if not indices:
                raise ReviewConflict('Unlock the selection before editing or regenerating.')
        return indices

    def replace(self, index: int, changes: dict) -> None:
        item = self.data.items[index]
        if item.locked:
            raise ReviewConflict('Unlock this item before editing.')
        current = item.value
        value = type(current).model_validate(current.model_dump() | changes, strict=True)
        if isinstance(value, Cut):
            value.start, value.end = round(value.start, 3), round(value.end, 3)
        self.data.items[index] = Item(value=value)
        try:
            self.document()
        except ValueError:
            self.data.items[index] = item
            raise

    def apply(self, request: ReviewAction, *, llm_url: str | None = None) -> None:
        indices = self.selection(request)
        if request.action == 'regenerate':
            from .review_planner import regenerate

            regenerate(self, indices, llm_url=llm_url)
        else:
            for i in indices:
                item = self.data.items[i]
                if request.action == 'edit':
                    self.replace(i, request.changes)
                elif request.action in ('accept', 'unaccept'):
                    item.accepted = request.action == 'accept'
                else:
                    item.locked = request.action == 'lock'
        self.data.sequence += 1

    def save(self) -> None:
        save(self.path, self.data)
