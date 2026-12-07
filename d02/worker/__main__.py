"""Allow running D02 CLI directly via `python -m d02 ...`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
