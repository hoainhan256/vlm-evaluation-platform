"""Per-sample inference orchestration for B03."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Callable

from worker.datasets import LoadedDataset, build_queued_bundle, validate_run_bundle
from worker.model_adapters import GenerationResult, ModelAdapter, ModelAdapterError

from .config import DatasetResolver
from .jobs import JobSpec
from .models import ModelFactory
from .store import RunStore


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _canonical_hash(payload: Any) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return "sha256:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _file_digest(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        with Path(path).open("rb") as handle:
            return "sha256:" + hashlib.file_digest(handle, "sha256").hexdigest()
    except OSError:
        # A missing image remains a per-sample inference failure; it must not abort dataset loading.
        return "missing"


def _sample_input_fingerprint(sample: Any) -> str:
    model_input = sample.to_model_input()
    return _canonical_hash(
        {
            "sample_id": model_input.sample_id,
            "question": model_input.question,
            "image_ref": model_input.image_ref,
            "image_sha256": _file_digest(model_input.image_path),
        }
    )


def _identity_dict(identity: Any) -> dict[str, Any]:
    return {
        "model_id": identity.model_id,
        "model_revision": identity.model_revision,
        "processor_revision": identity.processor_revision,
        "backend": identity.backend,
    }


def _run_fingerprint(
    *,
    identity: Any,
    dataset: Any,
    generation: dict[str, Any],
    sample_fingerprints: dict[str, str],
) -> str:
    return _canonical_hash(
        {
            "model": _identity_dict(identity),
            "dataset": dataset.to_component(),
            "generation": generation,
            "samples": sample_fingerprints,
        }
    )


_WINDOWS_PATH = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:\\[^\s\"']+")
_UNIX_PATH = re.compile(r"(?<![A-Za-z0-9])/(?:[^\s/]+/)+[^\s\"']*")


def _safe_error(error: BaseException) -> str:
    message = " ".join(str(error).split()) or type(error).__name__
    message = _WINDOWS_PATH.sub("[local-path]", message)
    message = _UNIX_PATH.sub("[local-path]", message)
    return message[:1000]


def _count_status(bundle: dict[str, Any], status: str) -> int:
    return sum(sample.get("status") == status for sample in bundle["samples"])


@dataclass(frozen=True, slots=True)
class RunnerResult:
    run_id: str
    status: str
    requested: int
    outputs: int
    failed: int
    skipped: int


class Runner:
    def __init__(
        self,
        *,
        store: RunStore,
        dataset_resolver: DatasetResolver,
        model_factory: ModelFactory,
        clock: Callable[[], str] = _utc_now,
    ) -> None:
        self.store = store
        self.dataset_resolver = dataset_resolver
        self.model_factory = model_factory
        self.clock = clock

    def run(self, job: JobSpec) -> RunnerResult:
        with self.store.lock(job.run_id):
            loaded = self.dataset_resolver.load(job.dataset_id, job.sample_ids)
            adapter = self.model_factory.create(job.model_id)
            try:
                identity = adapter.identity
                if job.mode == "create":
                    bundle = build_queued_bundle(
                        run_id=job.run_id,
                        model_id=identity.model_id,
                        model_label=self.model_factory.label(job.model_id),
                        model_revision=identity.model_revision,
                        dataset_info=loaded.info,
                        samples=loaded.samples,
                    )
                    sample_fingerprints = {
                        sample.sample_id: _sample_input_fingerprint(sample) for sample in loaded.samples
                    }
                    meta = self._new_meta(job, identity, loaded, sample_fingerprints)
                    self.store.create(bundle, meta)
                else:
                    bundle = self.store.load(job.run_id)
                    self._validate_resume_inputs(job, bundle, loaded)
                    meta = self.store.read_meta(job.run_id)
                    sample_fingerprints = {
                        sample.sample_id: _sample_input_fingerprint(sample) for sample in loaded.samples
                    }
                    self._validate_resume_fingerprint(job, identity, loaded, sample_fingerprints, meta)
                    self._validate_bundle_identity(job, bundle, identity, loaded)
                    self._validate_retry_targets(job, bundle)
                    self._register_resume_job(job, meta)
                    self.store.write_meta(job.run_id, meta)

                return self._execute(job, bundle, meta, loaded, adapter)
            finally:
                adapter.close()

    def _new_meta(self, job: JobSpec, identity: Any, loaded: LoadedDataset, sample_fingerprints: dict[str, str]) -> dict[str, Any]:
        fingerprint = _run_fingerprint(
            identity=identity,
            dataset=loaded.info,
            generation=job.generation_config,
            sample_fingerprints=sample_fingerprints,
        )
        return {
            "sidecar_schema_version": "0.1",
            "run_id": job.run_id,
            "requested_model_id": job.model_id,
            "model": _identity_dict(identity),
            "dataset": loaded.info.to_component(),
            "generation": job.generation_config,
            "fingerprint": fingerprint,
            "sample_fingerprints": sample_fingerprints,
            "job_ids": [job.job_id],
            "attempts": {sample_id: 0 for sample_id in job.sample_ids},
            "created_at": self.clock(),
            "updated_at": self.clock(),
        }

    def _validate_resume_inputs(self, job: JobSpec, bundle: dict[str, Any], loaded: LoadedDataset) -> None:
        if bundle["run_id"] != job.run_id:
            raise ValueError("Job run_id does not match the stored bundle")
        if bundle["dataset"]["id"] != job.dataset_id:
            raise ValueError("Job dataset_id does not match the stored bundle")
        stored_ids = [sample["sample_id"] for sample in bundle["samples"]]
        loaded_ids = [sample.sample_id for sample in loaded.samples]
        if set(stored_ids) != set(job.sample_ids) or set(loaded_ids) != set(stored_ids):
            raise ValueError("Resume must use the same canonical sample IDs as the original run")

    def _validate_resume_fingerprint(
        self,
        job: JobSpec,
        identity: Any,
        loaded: LoadedDataset,
        sample_fingerprints: dict[str, str],
        meta: dict[str, Any],
    ) -> None:
        expected = _run_fingerprint(
            identity=identity,
            dataset=loaded.info,
            generation=job.generation_config,
            sample_fingerprints=sample_fingerprints,
        )
        if meta.get("fingerprint") != expected:
            raise ValueError("Model, dataset, image, prompt, or generation config changed; refusing to resume")
        if meta.get("requested_model_id") != job.model_id:
            raise ValueError("Job model ID differs from the original run")

    def _register_resume_job(self, job: JobSpec, meta: dict[str, Any]) -> None:
        job_ids = meta.setdefault("job_ids", [])
        attempts = meta.setdefault("attempts", {})
        if job.retry_of is not None:
            if job.retry_of not in job_ids:
                raise ValueError("retry_of does not reference a job recorded for this run")
        if job.job_id not in job_ids:
            job_ids.append(job.job_id)
        for sample_id in job.sample_ids:
            attempts.setdefault(sample_id, 0)
        meta["updated_at"] = self.clock()

    @staticmethod
    def _validate_retry_targets(job: JobSpec, bundle: dict[str, Any]) -> None:
        if job.retry_of is None:
            return
        statuses = {sample["sample_id"]: sample["status"] for sample in bundle["samples"]}
        invalid = [sid for sid in job.retry_sample_ids if statuses.get(sid) != "failed"]
        if invalid:
            raise ValueError(f"Only failed samples may be retried: {invalid}")

    def _validate_bundle_identity(self, job: JobSpec, bundle: dict[str, Any], identity: Any, loaded: LoadedDataset) -> None:
        if bundle["model"]["id"] != identity.model_id:
            raise ValueError("Bundle model identity differs from the selected adapter")
        if bundle["model"].get("revision") != identity.model_revision:
            raise ValueError("Bundle model revision differs from the selected adapter")
        if bundle["dataset"]["id"] != loaded.info.id or bundle["dataset"].get("revision") != loaded.info.revision:
            raise ValueError("Bundle dataset identity/revision differs from the configured dataset")

    def _execute(self, job: JobSpec, bundle: dict[str, Any], meta: dict[str, Any], loaded: LoadedDataset, adapter: ModelAdapter) -> RunnerResult:
        source_by_id = {sample.sample_id: sample for sample in loaded.samples}
        bundle_by_id = {sample["sample_id"]: sample for sample in bundle["samples"]}
        target_ids = job.retry_sample_ids if job.retry_of is not None else job.sample_ids
        skipped = 0

        # Recover an interrupted sample. Its response is still null because only completed
        # outputs are committed; it can safely return to queued on resume.
        recovered = False
        for sample in bundle["samples"]:
            if sample["status"] == "running":
                sample["status"] = "queued"
                sample["response"] = None
                sample.pop("error", None)
                recovered = True
        if recovered:
            self._refresh_bundle(bundle)
            self.store.save(bundle)

        retry_ids = set(job.retry_sample_ids)
        eligible = [
            sample_id
            for sample_id in target_ids
            if bundle_by_id[sample_id]["status"] == "queued"
            or (bundle_by_id[sample_id]["status"] == "failed" and sample_id in retry_ids)
        ]
        prepare = getattr(adapter, "load", None)
        if eligible and callable(prepare):
            try:
                prepare()
            except Exception as exc:
                return self._fail_before_inference(job, bundle, meta, eligible, exc)

        for sample_id in target_ids:
            sample = bundle_by_id[sample_id]
            if sample["status"] == "completed":
                skipped += 1
                self._event(job, sample_id, "sample_skipped", attempts=meta["attempts"].get(sample_id, 0))
                continue
            if sample["status"] == "failed" and sample_id not in job.retry_sample_ids:
                skipped += 1
                self._event(job, sample_id, "sample_skipped", attempts=meta["attempts"].get(sample_id, 0))
                continue
            if sample["status"] not in {"queued", "failed"}:
                raise ValueError(f"Sample {sample_id!r} has unsupported state {sample['status']!r}")
            self._run_sample(job, sample, source_by_id[sample_id], adapter, meta)

        self._refresh_bundle(bundle)
        self.store.save(bundle)
        return RunnerResult(
            run_id=job.run_id,
            status=bundle["status"],
            requested=bundle["progress"]["requested"],
            outputs=bundle["progress"]["outputs"],
            failed=_count_status(bundle, "failed"),
            skipped=skipped,
        )

    def _fail_before_inference(
        self,
        job: JobSpec,
        bundle: dict[str, Any],
        meta: dict[str, Any],
        sample_ids: list[str],
        error: Exception,
    ) -> RunnerResult:
        message = _safe_error(error)
        attempts = meta.setdefault("attempts", {})
        by_id = {sample["sample_id"]: sample for sample in bundle["samples"]}
        for sample_id in sample_ids:
            sample = by_id[sample_id]
            sample["status"] = "failed"
            sample["response"] = None
            sample["error"] = message
            attempts[sample_id] = attempts.get(sample_id, 0) + 1
            self._event(
                job,
                sample_id,
                "sample_failed",
                attempts=attempts[sample_id],
                error_type=type(error).__name__,
                error=message,
            )
            self._refresh_bundle(bundle)
            self.store.save(bundle)
        meta["updated_at"] = self.clock()
        meta["last_job_error"] = message
        self.store.write_meta(job.run_id, meta)
        self._event(job, "", "job_failed", error_type=type(error).__name__, error=message)
        self._refresh_bundle(bundle)
        self.store.save(bundle)
        return RunnerResult(
            run_id=job.run_id,
            status=bundle["status"],
            requested=bundle["progress"]["requested"],
            outputs=bundle["progress"]["outputs"],
            failed=_count_status(bundle, "failed"),
            skipped=0,
        )

    def _run_sample(self, job: JobSpec, target: dict[str, Any], source: Any, adapter: ModelAdapter, meta: dict[str, Any]) -> None:
        target["status"] = "running"
        target["response"] = None
        target.pop("error", None)
        bundle = self.store.load(job.run_id)
        self._replace_sample(bundle, target)
        self._refresh_bundle(bundle)
        self.store.save(bundle)

        attempts = meta.setdefault("attempts", {})
        attempts[target["sample_id"]] = attempts.get(target["sample_id"], 0) + 1
        meta["updated_at"] = self.clock()
        self.store.write_meta(job.run_id, meta)
        self._event(job, target["sample_id"], "sample_started", attempts=attempts[target["sample_id"]])

        try:
            model_input = source.to_model_input()
            request = model_input.to_generation_request(max_new_tokens=job.max_new_tokens)
            result = adapter.generate(request)
            if not isinstance(result, GenerationResult):
                raise ModelAdapterError("Adapter returned an invalid result")
            if result.sample_id != target["sample_id"]:
                raise ModelAdapterError("Adapter returned a different sample_id")
            if not isinstance(result.raw_response, str):
                raise ModelAdapterError("Adapter returned a non-string response")
            if isinstance(result.elapsed_ms, bool) or not isinstance(result.elapsed_ms, (int, float)) or not math.isfinite(result.elapsed_ms) or result.elapsed_ms < 0:
                raise ModelAdapterError("Adapter returned an invalid elapsed_ms value")
            if result.generated_tokens is not None and (type(result.generated_tokens) is not int or result.generated_tokens < 0):
                raise ModelAdapterError("Adapter returned an invalid generated_tokens value")
            if result.finish_reason not in {"stop", "length", "unknown"}:
                raise ModelAdapterError("Adapter returned an invalid finish_reason")
            target["status"] = "completed"
            target["response"] = result.raw_response
            target.pop("error", None)
            completion_fields = {
                "attempts": attempts[target["sample_id"]],
                "elapsed_ms": result.elapsed_ms,
                "generated_tokens": result.generated_tokens,
                "finish_reason": result.finish_reason,
            }
            failure = None
        except Exception as exc:
            target["status"] = "failed"
            target["response"] = None
            target["error"] = _safe_error(exc)
            completion_fields = None
            failure = exc

        bundle = self.store.load(job.run_id)
        self._replace_sample(bundle, target)
        self._refresh_bundle(bundle)
        self.store.save(bundle)
        if failure is None:
            self._event(job, target["sample_id"], "sample_completed", **completion_fields)
        else:
            self._event(
                job,
                target["sample_id"],
                "sample_failed",
                attempts=attempts[target["sample_id"]],
                error_type=type(failure).__name__,
                error=_safe_error(failure),
            )

    @staticmethod
    def _replace_sample(bundle: dict[str, Any], updated: dict[str, Any]) -> None:
        for index, sample in enumerate(bundle["samples"]):
            if sample["sample_id"] == updated["sample_id"]:
                bundle["samples"][index] = updated
                return
        raise ValueError(f"Sample {updated['sample_id']!r} is missing from the stored bundle")

    @staticmethod
    def _refresh_bundle(bundle: dict[str, Any]) -> None:
        statuses = [sample["status"] for sample in bundle["samples"]]
        bundle["progress"]["outputs"] = statuses.count("completed")
        if "failed" in statuses:
            bundle["status"] = "failed"
        elif all(status == "completed" for status in statuses):
            bundle["status"] = "completed"
        elif "running" in statuses or "completed" in statuses:
            bundle["status"] = "running"
        else:
            bundle["status"] = "queued"
        validate_run_bundle(bundle)

    def _event(self, job: JobSpec, sample_id: str, event: str, **fields: Any) -> None:
        payload = {
            "event_schema_version": "0.1",
            "timestamp": self.clock(),
            "run_id": job.run_id,
            "job_id": job.job_id,
            "sample_id": sample_id,
            "event": event,
            **fields,
        }
        # Do not serialize prompts, references, raw response text, or local paths.
        self.store.append_event(job.run_id, payload)
