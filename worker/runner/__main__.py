"""Run one local B03 inference job from a JSON file."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from worker.model_adapters import ModelAdapterError

from .config import DatasetResolver, WorkerConfigError
from .jobs import JobSource, JobValidationError, JsonFileJobSource
from .models import ModelRegistry
from .engine import Runner
from .store import FileRunStore, RunStoreError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, type=Path, help="Local job JSON fixture, schema v0.1")
    parser.add_argument("--config", type=Path, help="Worker-only dataset config JSON; defaults to VLM_WORKER_CONFIG")
    parser.add_argument("--artifact-root", type=Path, help="Local run output directory; defaults to VLM_ARTIFACT_ROOT or artifacts/runs")
    parser.add_argument("--run-bundle", type=Path, help="Existing bundle path used only with mode=resume")
    args = parser.parse_args(argv)

    try:
        job_source: JobSource = JsonFileJobSource(args.job)
        job = job_source.load()
        config_path = args.config or (Path(os.environ["VLM_WORKER_CONFIG"]) if os.environ.get("VLM_WORKER_CONFIG") else None)
        if config_path is None:
            raise WorkerConfigError("Pass --config or set VLM_WORKER_CONFIG")
        resolver = DatasetResolver.from_file(config_path)
        env_artifact_root = os.environ.get("VLM_ARTIFACT_ROOT")
        artifact_root = args.artifact_root or (Path(env_artifact_root) if env_artifact_root else None) or resolver.artifact_root or Path("artifacts/runs")
        store = FileRunStore(artifact_root)
        if args.run_bundle is not None:
            if job.mode != "resume":
                raise JobValidationError("--run-bundle is valid only with mode=resume")
            override = Path(args.run_bundle).expanduser().resolve()
            if override.name != "run-bundle.json" or override.parent.name != job.run_id:
                raise JobValidationError("--run-bundle must point to <artifact-root>/<run_id>/run-bundle.json")
            store = FileRunStore(override.parent.parent)
        result = Runner(store=store, dataset_resolver=resolver, model_factory=ModelRegistry()).run(job)
        print(json.dumps({
            "run_id": result.run_id,
            "status": result.status,
            "requested": result.requested,
            "outputs": result.outputs,
            "failed": result.failed,
            "skipped": result.skipped,
        }, ensure_ascii=False))
        return 1 if result.status == "failed" else 0
    except (JobValidationError, WorkerConfigError, RunStoreError, ModelAdapterError, ValueError, OSError) as exc:
        parser.exit(2, f"B03 runner could not complete: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
