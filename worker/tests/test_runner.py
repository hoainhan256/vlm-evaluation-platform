import json
import tempfile
import unittest
from pathlib import Path

from worker.model_adapters import GenerationRequest, GenerationResult, ModelAdapterError, ModelIdentity, ModelInputError
from worker.runner.config import DatasetLocation, DatasetResolver
from worker.runner.engine import Runner
from worker.runner.jobs import JobSpec, JobValidationError
from worker.runner.store import FileRunStore


SAMPLE_IDS = ["mmhal-000", "mmhal-001", "mmhal-002"]


class RecordingAdapter:
    identity = ModelIdentity("test/fake", "model-rev-1", "processor-rev-1", "test")

    def __init__(self, *, failures=(), fail_load=False, crash_on=None):
        self.failures = set(failures)
        self.fail_load = fail_load
        self.crash_on = crash_on
        self.requests: list[GenerationRequest] = []
        self.load_calls = 0
        self.closed = False

    def load(self):
        self.load_calls += 1
        if self.fail_load:
            raise ModelAdapterError("test model load failed")

    def generate(self, request: GenerationRequest) -> GenerationResult:
        self.requests.append(request)
        if request.sample_id == self.crash_on:
            raise KeyboardInterrupt("simulated process interruption")
        if request.sample_id in self.failures:
            raise ModelInputError(f"simulated failure for {request.sample_id}")
        return GenerationResult(
            sample_id=request.sample_id,
            raw_response=f"  answer for {request.sample_id}  ",
            elapsed_ms=1.5,
            generated_tokens=3,
            finish_reason="stop",
        )

    def close(self):
        self.closed = True


class AdapterFactory:
    def __init__(self, *adapters):
        self.adapters = list(adapters)
        self.created: list[RecordingAdapter] = []

    def create(self, _model_id):
        adapter = self.adapters.pop(0)
        self.created.append(adapter)
        return adapter

    @staticmethod
    def label(_model_id):
        return "Test fake model"


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / "mmhal.json"
        rows = []
        image_dir = self.root / "artifacts" / "datasets" / "mmhal" / "images"
        image_dir.mkdir(parents=True)
        for index, sample_id in enumerate(SAMPLE_IDS, start=1):
            image_name = f"image-{index}.jpg"
            rows.append({
                "image_id": f"image-{index}",
                "image_src": f"https://example.test/{image_name}",
                "question": f"Question {index}?",
                "gt_answer": f"Reference {index}",
                "image_content": ["object"],
            })
            (image_dir / image_name).write_bytes(f"image bytes {index}".encode())
        self.source.write_text(json.dumps(rows), encoding="utf-8")
        self.store = FileRunStore(self.root / "runs")
        self.resolver = DatasetResolver({
            "mmhal": DatasetLocation(
                source=self.source,
                artifact_root=self.root / "artifacts",
            )
        })

    def tearDown(self):
        self.temp.cleanup()

    def job(self, *, mode="create", job_id="job-1", run_id="run-1", retry_of=None, retry_ids=(), sample_ids=None):
        return JobSpec.from_dict({
            "job_schema_version": "0.1",
            "job_id": job_id,
            "kind": "infer",
            "mode": mode,
            "run_id": run_id,
            "config": {
                "model_id": "test-model",
                "dataset_id": "mmhal",
                "generation": {"max_new_tokens": 64},
            },
            "sample_ids": list(sample_ids or SAMPLE_IDS),
            "retry_of": retry_of,
            "retry_sample_ids": list(retry_ids),
        })

    def runner(self, *adapters):
        factory = AdapterFactory(*adapters)
        return Runner(
            store=self.store,
            dataset_resolver=self.resolver,
            model_factory=factory,
            clock=lambda: "2026-12-07T00:00:00Z",
        ), factory

    def test_web_jobs_use_the_notebook_generation_profile_for_each_model(self):
        for model_id, expected in (
            ("smolvlm2-2.2b-instruct", (256, "b04-image-question-v1")),
            ("qwen3-vl-4b-instruct", (512, "mmhal-qwen3-kaggle-v1")),
            ("phi4-multimodal-instruct", (256, "mmhal-phi4-notebook-v1")),
        ):
            with self.subTest(model_id=model_id):
                job = JobSpec.from_dict({
                    "job_schema_version": "0.1",
                    "job_id": "job",
                    "kind": "infer",
                    "mode": "create",
                    "run_id": "run",
                    "config": {"model_id": model_id, "dataset_id": "mmhal"},
                    "sample_ids": SAMPLE_IDS,
                })
                self.assertEqual(job.generation_config, {
                    "max_new_tokens": expected[0],
                    "prompt_template_id": expected[1],
                })

    def test_success_writes_each_raw_response_and_never_sends_reference(self):
        adapter = RecordingAdapter()
        runner, factory = self.runner(adapter)
        result = runner.run(self.job())

        bundle = self.store.load("run-1")
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.outputs, 3)
        self.assertEqual([sample["status"] for sample in bundle["samples"]], ["completed"] * 3)
        self.assertEqual(bundle["samples"][0]["response"], "  answer for mmhal-000  ")
        self.assertEqual(bundle["samples"][0]["reference"], "Reference 1")
        self.assertEqual(len(adapter.requests), 3)
        self.assertFalse(any(hasattr(request, "reference") for request in adapter.requests))
        self.assertTrue(adapter.closed)
        self.assertEqual(len(factory.created), 1)
        meta = self.store.read_meta("run-1")
        self.assertIn("processor_revision", meta["model"])
        events = [json.loads(line) for line in self.store.events_path("run-1").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(sum(event["event"] == "sample_completed" for event in events), 3)
        self.assertNotIn("Reference 1", self.store.events_path("run-1").read_text(encoding="utf-8"))

    def test_one_sample_failure_is_saved_and_later_samples_still_run(self):
        adapter = RecordingAdapter(failures={"mmhal-001"})
        runner, _ = self.runner(adapter)
        result = runner.run(self.job())

        bundle = self.store.load("run-1")
        self.assertEqual(result.status, "failed")
        self.assertEqual([sample["status"] for sample in bundle["samples"]], ["completed", "failed", "completed"])
        self.assertEqual([request.sample_id for request in adapter.requests], SAMPLE_IDS)
        self.assertIn("simulated failure", bundle["samples"][1]["error"])

    def test_model_load_failure_marks_samples_and_closes_adapter(self):
        adapter = RecordingAdapter(fail_load=True)
        runner, _ = self.runner(adapter)
        result = runner.run(self.job())

        bundle = self.store.load("run-1")
        self.assertEqual(result.status, "failed")
        self.assertEqual([sample["status"] for sample in bundle["samples"]], ["failed"] * 3)
        self.assertEqual(adapter.requests, [])
        self.assertEqual(adapter.load_calls, 1)
        self.assertTrue(adapter.closed)

    def test_resume_skips_completed_without_loading_or_generating(self):
        first = RecordingAdapter()
        runner, _ = self.runner(first)
        runner.run(self.job())

        second = RecordingAdapter()
        resume_runner, _ = self.runner(second)
        result = resume_runner.run(self.job(mode="resume", job_id="job-2"))

        self.assertEqual(result.status, "completed")
        self.assertEqual(result.skipped, 3)
        self.assertEqual(second.load_calls, 0)
        self.assertEqual(second.requests, [])
        self.assertTrue(second.closed)

    def test_retry_runs_only_explicit_failed_sample(self):
        first = RecordingAdapter(failures={"mmhal-001"})
        runner, _ = self.runner(first)
        runner.run(self.job())

        retry_adapter = RecordingAdapter()
        retry_runner, _ = self.runner(retry_adapter)
        result = retry_runner.run(self.job(
            mode="resume",
            job_id="job-2",
            retry_of="job-1",
            retry_ids=["mmhal-001"],
        ))

        self.assertEqual(result.status, "completed")
        self.assertEqual([request.sample_id for request in retry_adapter.requests], ["mmhal-001"])
        self.assertEqual([sample["status"] for sample in self.store.load("run-1")["samples"]], ["completed"] * 3)

    def test_interrupted_sample_is_recovered_and_completed_outputs_are_not_repeated(self):
        first = RecordingAdapter(crash_on="mmhal-001")
        runner, _ = self.runner(first)
        with self.assertRaises(KeyboardInterrupt):
            runner.run(self.job())

        partial = self.store.load("run-1")
        self.assertEqual([sample["status"] for sample in partial["samples"]], ["completed", "running", "queued"])
        self.assertTrue(first.closed)

        second = RecordingAdapter()
        resume_runner, _ = self.runner(second)
        result = resume_runner.run(self.job(mode="resume", job_id="job-2"))

        self.assertEqual(result.status, "completed")
        self.assertEqual([request.sample_id for request in second.requests], ["mmhal-001", "mmhal-002"])
        self.assertEqual(result.outputs, 3)

    def test_resume_rejects_changed_source_without_overwriting_saved_bundle(self):
        first = RecordingAdapter()
        runner, _ = self.runner(first)
        runner.run(self.job())
        before = json.dumps(self.store.load("run-1"), sort_keys=True)

        rows = json.loads(self.source.read_text(encoding="utf-8"))
        rows[0]["question"] = "Changed question?"
        self.source.write_text(json.dumps(rows), encoding="utf-8")
        adapter = RecordingAdapter()
        resume_runner, _ = self.runner(adapter)

        with self.assertRaisesRegex(ValueError, "refusing to resume"):
            resume_runner.run(self.job(mode="resume", job_id="job-2"))
        self.assertEqual(json.dumps(self.store.load("run-1"), sort_keys=True), before)
        self.assertEqual(adapter.requests, [])
        self.assertTrue(adapter.closed)

    def test_job_rejects_duplicate_sample_ids_and_non_infer_kind(self):
        raw = {
            "job_schema_version": "0.1",
            "job_id": "job-1",
            "kind": "infer",
            "mode": "create",
            "run_id": "run-1",
            "config": {"model_id": "test-model", "dataset_id": "mmhal"},
            "sample_ids": ["mmhal-000", "mmhal-000"],
        }
        with self.assertRaises(JobValidationError):
            JobSpec.from_dict(raw)
        raw["sample_ids"] = ["mmhal-000"]
        raw["kind"] = "evaluate"
        with self.assertRaises(JobValidationError):
            JobSpec.from_dict(raw)

    def test_fixture_json_files_parse_as_expected(self):
        fixtures = Path(__file__).parent / "fixtures"
        create = JobSpec.read(fixtures / "b03_job_create.json")
        resume = JobSpec.read(fixtures / "b03_job_resume.json")
        self.assertEqual(create.mode, "create")
        self.assertEqual(resume.retry_sample_ids, ("mmhal-017",))


if __name__ == "__main__":
    unittest.main()
