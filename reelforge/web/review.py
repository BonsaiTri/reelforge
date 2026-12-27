"""Review saved artifacts only; a model request must never hold the job registry lock."""

from __future__ import annotations

from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import JSONResponse

from ..duration import DurationPolicy
from ..engine.cache_lock import FileLock
from ..review import Review, ReviewAction, ReviewConflict
from ..review_planner import PlannerUnavailable
from ..studio import load
from .queue_api import ID


def _policy(manifest: Path | None, folder: Path) -> DurationPolicy | None:
    if manifest and manifest.is_file() and manifest.resolve() == manifest and manifest.is_relative_to(folder):
        details = load(manifest).get('details', {})
        target = details.get('duration', {})
        if target.get('mode') == 'strict':
            return DurationPolicy(requested=target['requested'], tolerance=target['tolerance'])
    return None


def mount(app):
    studio, registry = app.state.studio, app.state.registry
    root = app.state.work_root

    def read(key, board):
        policy = url = None
        if board:
            folder = studio.folder(key)
            if folder in studio.active:
                raise HTTPException(409, 'Studio is busy. Wait for the current job before reviewing.')
            source = folder / 'project.json'
        else:
            job = registry.get(key)
            if not ID.fullmatch(key) or not job or job.args.get('kind') == 'motion':
                raise HTTPException(404, 'Footage review requires a footage job.')
            if job.busy or job.status != 'completed':
                raise HTTPException(409, 'Footage review requires a completed plan. Finish planning first.')
            folder = root / key
            source = job.edl
            url = job.args.get('llm_url')
            policy = _policy(job.manifest, folder)
        if (not source or not source.is_file() or source.resolve() != source
                or not source.is_relative_to(folder) or not folder.is_relative_to(root)):
            raise HTTPException(404, 'Review requires a saved board or EDL. Create a plan first.')
        return Review.open(source, studio=board, policy=policy), url

    def handle(key, *, board=False, action=None, download=False):
        try:
            with registry.lock:
                review, url = read(key, board)
                if action and registry.policy:
                    raise HTTPException(409, 'Server is stopping')
            if download:
                return JSONResponse(review.document(), headers={
                    'Content-Disposition': 'attachment; filename="reviewed.edl.json"',
                    'Cache-Control': 'no-store',
                })
            if action:
                review.apply(action, llm_url=url)
                # Compare and publish under one lock. A concurrent lock, legacy
                # save, hidden job, shutdown or replan must win over a slow model.
                with registry.lock:
                    current, _ = read(key, board)
                    if registry.policy or current.path != review.path:
                        raise HTTPException(409, 'Review unavailable. Reopen before editing.')
                    lock = review.path.with_suffix('.lock')
                    if lock.is_symlink():
                        raise ValueError('Invalid review lock')
                    with FileLock(lock, timeout=0):
                        current, _ = read(key, board)
                        current.selection(action)
                        review.save()
            return JSONResponse(review.response(), headers={'Cache-Control': 'no-store'})
        except ReviewConflict as exc:
            raise HTTPException(409, str(exc)) from None
        except PlannerUnavailable:
            raise HTTPException(503, 'Regeneration unavailable. Check your local model and network policy '
                                'or edit manually.') from None
        except OSError:
            raise HTTPException(503, 'Review storage unavailable. Check permissions and space.') from None
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
            raise HTTPException(422, 'Check scene fields, duration, overlap and source bounds '
                                'or correct the selection manually.') from None

    @app.get('/studio/api/p/{name}/review')
    def studio_review(name: str):
        return handle(name, board=True)

    @app.post('/studio/api/p/{name}/review')
    def studio_update(name: str, action: ReviewAction):
        return handle(name, board=True, action=action)

    @app.get('/jobs/{key}/review')
    def footage_review(key: str):
        return handle(key)

    @app.post('/jobs/{key}/review')
    def footage_update(key: str, action: ReviewAction):
        return handle(key, action=action)

    @app.get('/jobs/{key}/review/edl')
    def reviewed_edl(key: str):
        return handle(key, download=True)
