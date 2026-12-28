"""Local hardware inventory and narrowly scoped, authenticated model actions."""
from __future__ import annotations

import os
import platform
import shutil
import threading

from fastapi import HTTPException, Request

from .. import model_store
from ..engine import network
from .queue_api import authorize


def hardware(root):
    result = dict(system=platform.system(), architecture=platform.machine(), cores=os.cpu_count(),
                  free_gb=round(shutil.disk_usage(root).free / 2**30, 1), providers=[])
    try:
        import psutil

        result['ram_gb'] = round(psutil.virtual_memory().total / 2**30, 1)
    except (ImportError, OSError):
        pass
    try:
        import onnxruntime as ort

        result['providers'] = ort.get_available_providers()
    except (ImportError, OSError, RuntimeError):
        pass
    return result


def mount(app):
    running = threading.Lock()

    @app.get('/api/models')
    def inventory():
        return dict(model=model_store.status(), sortformer=model_store.status('sortformer'),
                    hardware=hardware(app.state.work_root),
                    download=network.current_mode() is network.NetworkMode.EXTERNAL,
                    busy=running.locked())

    @app.post('/api/models/{action}')
    def manage(action: str, request: Request, model: str = 'parakeet'):
        authorize(request)
        if model not in ('parakeet', 'sortformer'):
            raise HTTPException(404, 'Unknown managed model')
        if action not in ('install', 'remove', 'verify'):
            raise HTTPException(404, 'Unknown model action')
        if action == 'install' and network.current_mode() is not network.NetworkMode.EXTERNAL:
            raise HTTPException(403, 'Downloads disabled. Use local import or the setup launcher.')
        if not running.acquire(blocking=False):
            raise HTTPException(409, 'Another model operation is running')
        try:
            if action == 'remove':
                from .lifecycle import ACTIVE

                registry = app.state.registry
                with registry.lock:
                    if app.state.studio.tokens or any(j.busy or j.status in ACTIVE
                                                      for j in registry.jobs.values()):
                        raise HTTPException(409, 'Wait for jobs to finish before removing a model')
                model_store.remove(model)
            elif action == 'install':
                model_store.provision(model)
            else:
                model_store.verify(model)
            return model_store.status(model)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(409, f'Model {action} failed ({type(exc).__name__}). '
                                'Check the runtime and files with Repair.') from exc
        finally:
            running.release()
