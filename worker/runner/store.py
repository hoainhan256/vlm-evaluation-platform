"""Atomic file-backed run storage for the B03 pilot."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Iterator, Protocol

from worker.datasets import validate_run_bundle


class RunStoreError(RuntimeError):
    """A local run could not be safely read or written."""


class RunStore(Protocol):
    def create(self, bundle: dict[str, Any], meta: dict[str, Any]) -> None: ...
    def load(self, run_id: str) -> dict[str, Any]: ...
    def save(self, bundle: dict[str, Any]) -> None: ...
    def read_meta(self, run_id: str) -> dict[str, Any]: ...
    def write_meta(self, run_id: str, meta: dict[str, Any]) -> None: ...
    def append_event(self, run_id: str, event: dict[str, Any]) -> None: ...
    def lock(self, run_id: str): ...


_SAFE_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _validate_run_id(run_id: str) -> str:
    if not isinstance(run_id, str) or not _SAFE_RUN_ID.fullmatch(run_id) or run_id in {".", ".."}:
        raise RunStoreError("run_id contains unsupported characters")
    return run_id


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


class FileRunStore:
    """One bundle per run, atomically replaced after each sample for the pilot."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root).expanduser().resolve()

    def run_dir(self, run_id: str) -> Path:
        return self.root / _validate_run_id(run_id)

    def bundle_path(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "run-bundle.json"

    def meta_path(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "meta.json"

    def events_path(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "events.jsonl"

    @contextmanager
    def lock(self, run_id: str) -> Iterator[None]:
        run_dir = self.run_dir(run_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        lock_path = run_dir / ".runner.lock"
        handle = lock_path.open("a+b")
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0, os.SEEK_END)
                if handle.tell() == 0:
                    handle.write(b"\0")
                    handle.flush()
                handle.seek(0)
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError as exc:
                    raise RunStoreError(f"Run {run_id!r} is already locked by another runner") from exc
            else:
                import fcntl

                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    raise RunStoreError(f"Run {run_id!r} is already locked by another runner") from exc
            yield
        finally:
            try:
                if os.name == "nt":
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            handle.close()

    def create(self, bundle: dict[str, Any], meta: dict[str, Any]) -> None:
        run_id = _validate_run_id(bundle.get("run_id"))
        path = self.bundle_path(run_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise RunStoreError(f"Run {run_id!r} already exists; use resume mode")
        validate_run_bundle(bundle)
        self.write_meta(run_id, meta)
        try:
            _atomic_json(path, bundle)
        except Exception:
            self.meta_path(run_id).unlink(missing_ok=True)
            raise

    def load(self, run_id: str) -> dict[str, Any]:
        path = self.bundle_path(run_id)
        try:
            bundle = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RunStoreError(f"Cannot read run bundle for {run_id!r}: {type(exc).__name__}") from exc
        try:
            return validate_run_bundle(bundle)
        except Exception as exc:
            raise RunStoreError(f"Run bundle {run_id!r} failed validation: {exc}") from exc

    def save(self, bundle: dict[str, Any]) -> None:
        run_id = _validate_run_id(bundle.get("run_id"))
        validate_run_bundle(bundle)
        _atomic_json(self.bundle_path(run_id), bundle)

    def read_meta(self, run_id: str) -> dict[str, Any]:
        path = self.meta_path(run_id)
        try:
            meta = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RunStoreError(f"Cannot read run metadata for {run_id!r}: {type(exc).__name__}") from exc
        if not isinstance(meta, dict):
            raise RunStoreError("Run metadata must be an object")
        return meta

    def write_meta(self, run_id: str, meta: dict[str, Any]) -> None:
        _atomic_json(self.meta_path(run_id), meta)

    def append_event(self, run_id: str, event: dict[str, Any]) -> None:
        path = self.events_path(run_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._repair_event_tail(path)
        encoded = (json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        with path.open("ab") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())

    @staticmethod
    def _repair_event_tail(path: Path) -> None:
        if not path.exists() or path.stat().st_size == 0:
            return
        with path.open("r+b") as handle:
            handle.seek(0, os.SEEK_END)
            if handle.read(1) == b"\n":
                return
            position = handle.tell() - 1
            while position >= 0:
                handle.seek(position)
                if handle.read(1) == b"\n":
                    handle.truncate(position + 1)
                    return
                position -= 1
            handle.truncate(0)
