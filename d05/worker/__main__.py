"""Allow running D05 CLI via `python -m d05.worker`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
