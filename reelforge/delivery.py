"""File publication boundary for pipeline attempts replacing an existing export."""
from __future__ import annotations

import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

from . import jobs
from .engine.cache import _replace_retry


@contextmanager
def delivery(out: Path, job, cancel):
    """Keep a rejected replacement for review without overwriting a prior master."""
    cancel.check()
    if not out.exists():
        # First deliveries retain the legacy no-ship draft at the requested path.
        yield out
        return
    fd, name = tempfile.mkstemp(dir=out.parent, prefix='.rf-candidate-', suffix=out.suffix)
    os.close(fd)
    candidate = Path(name)
    try:
        yield candidate
        cancel.check()
        if not candidate.stat().st_size:
            raise OSError('Cannot publish an empty export')
        _replace_retry(candidate, out)
    except Exception:
        if job.qa_disposition == jobs.QA_NO_SHIP:
            job.artifacts['rejected'] = str(candidate)
            job.save()
        else:
            candidate.unlink(missing_ok=True)
            if job.qa_disposition == jobs.QA_SHIP:
                job.qa_disposition = None
                job.detail('artifact_state', {'state': 'missing', 'reason': 'publication failed'})
        raise
