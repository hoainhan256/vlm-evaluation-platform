"""Validation for the local B03 job fixture format (not the shared API schema)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Protocol

from worker.model_adapters.mmhal_models import MMHAL_MODELS


class JobValidationError(ValueError):
    """A local runner job is malformed or outside the pilot's scope."""


class JobSource(Protocol):
    def load(self) -> "JobSpec": ...


class JsonFileJobSource:
    """Pilot job source; B02 can replace this port after a shared worker contract is approved."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def load(self) -> "JobSpec":
        return JobSpec.read(self.path)


def _nonempty(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise JobValidationError(f"{name} must be a non-empty string")
    return value.strip()


@dataclass(frozen=True, slots=True)
class JobSpec:
    job_id: str
    mode: str
    run_id: str
    model_id: str
    dataset_id: str
    sample_ids: tuple[str, ...]
    max_new_tokens: int = 256
    retry_of: str | None = None
    retry_sample_ids: tuple[str, ...] = ()
    schema_version: str = "0.1"

    @classmethod
    def from_dict(cls, raw: Any) -> "JobSpec":
        if not isinstance(raw, dict):
            raise JobValidationError("Job must be a JSON object")

        allowed = {
            "job_schema_version",
            "job_id",
            "kind",
            "mode",
            "run_id",
            "config",
            "sample_ids",
            "retry_of",
            "retry_sample_ids",
        }
        extra = sorted(set(raw) - allowed)
        missing = sorted(allowed - {"retry_of", "retry_sample_ids"} - set(raw))
        if extra:
            raise JobValidationError(f"Unsupported job field(s): {extra}")
        if missing:
            raise JobValidationError(f"Missing job field(s): {missing}")
        if raw["job_schema_version"] != "0.1":
            raise JobValidationError("Unsupported job_schema_version")
        if raw["kind"] != "infer":
            raise JobValidationError("B03 runner only accepts kind='infer'")

        mode = _nonempty(raw["mode"], "mode")
        if mode not in {"create", "resume"}:
            raise JobValidationError("mode must be 'create' or 'resume'")
        job_id = _nonempty(raw["job_id"], "job_id")
        run_id = _nonempty(raw["run_id"], "run_id")

        config = raw["config"]
        if not isinstance(config, dict) or set(config) - {"model_id", "dataset_id", "generation"}:
            raise JobValidationError("config must contain model_id, dataset_id, and generation only")
        if not {"model_id", "dataset_id"}.issubset(config):
            raise JobValidationError("config.model_id and config.dataset_id are required")
        model_id = _nonempty(config["model_id"], "config.model_id")
        dataset_id = _nonempty(config["dataset_id"], "config.dataset_id")
        generation = config.get("generation", {})
        if not isinstance(generation, dict) or set(generation) - {"max_new_tokens"}:
            raise JobValidationError("generation supports max_new_tokens only in job v0.1")
        profile = MMHAL_MODELS.get(model_id)
        max_new_tokens = generation.get("max_new_tokens", profile.max_new_tokens if profile else 256)
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise JobValidationError("generation.max_new_tokens must be a positive integer")

        sample_ids = cls._ids(raw["sample_ids"], "sample_ids")
        retry_of_raw = raw.get("retry_of")
        retry_of = None if retry_of_raw is None else _nonempty(retry_of_raw, "retry_of")
        retry_ids = cls._ids(raw.get("retry_sample_ids", []), "retry_sample_ids", allow_empty=True)
        if retry_ids and retry_of is None:
            raise JobValidationError("retry_of is required when retry_sample_ids is set")
        if retry_of is not None and not retry_ids:
            raise JobValidationError("retry_sample_ids is required when retry_of is set")
        if not set(retry_ids).issubset(sample_ids):
            raise JobValidationError("retry_sample_ids must be included in sample_ids")
        if mode == "create" and (retry_of is not None or retry_ids):
            raise JobValidationError("create jobs cannot retry samples")

        return cls(
            job_id=job_id,
            mode=mode,
            run_id=run_id,
            model_id=model_id,
            dataset_id=dataset_id,
            sample_ids=sample_ids,
            max_new_tokens=max_new_tokens,
            retry_of=retry_of,
            retry_sample_ids=retry_ids,
        )

    @staticmethod
    def _ids(raw: Any, name: str, *, allow_empty: bool = False) -> tuple[str, ...]:
        if not isinstance(raw, list) or (not raw and not allow_empty):
            qualifier = "an array" if allow_empty else "a non-empty array"
            raise JobValidationError(f"{name} must be {qualifier}")
        ids = tuple(_nonempty(value, f"{name} entry") for value in raw)
        if len(ids) != len(set(ids)):
            raise JobValidationError(f"{name} must not contain duplicate IDs")
        return ids

    @classmethod
    def read(cls, path: Path) -> "JobSpec":
        target = Path(path)
        try:
            raw = json.loads(target.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as exc:
            raise JobValidationError(f"Cannot read job JSON {target}: {exc}") from exc
        return cls.from_dict(raw)

    @property
    def generation_config(self) -> dict[str, Any]:
        profile = MMHAL_MODELS.get(self.model_id)
        return {
            "max_new_tokens": self.max_new_tokens,
            "prompt_template_id": profile.prompt_template_id if profile else "b04-image-question-v1",
        }
