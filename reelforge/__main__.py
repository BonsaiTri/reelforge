"""Allow `python -m reelforge` as an entry point."""

from reelforge.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
