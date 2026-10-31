"""PyInstaller entry point for the desktop app.

The spec must point here rather than at `reelforge/desktop.py` directly:
PyInstaller runs a script target as `__main__` *outside* its package, so
`Path(__file__).parent` resolves to the unpack dir (`_MEIxxxx`) and every
resource lookup — starting with the GUI HTML — misses. A one-line launcher keeps
`reelforge.desktop` a normal package module with a correct `__file__` and makes
`from reelforge.web import server` resolve like it does in a normal install.
"""

from reelforge.desktop import main

if __name__ == "__main__":
    raise SystemExit(main())
