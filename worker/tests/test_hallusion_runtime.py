import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from worker.hallusion.model_runtime import HallusionModelRuntime
from worker.hallusion.perturb import GRAY_PIXEL_VALUE, SWAP_SEED, build_swap_map, make_gray_image
from worker.hallusion.probs import (
    NO_TOKEN_VARIANTS,
    YES_TOKEN_VARIANTS,
    extract_yes_no_probs,
    find_single_token_ids,
)
from worker.hallusion.runner import (
    main as runner_main,
    merge_jsonl,
    run_inference,
    write_kaggle_notebook,
)
from worker.hallusion.schemas import (
    FORBIDDEN_INFERENCE_KEYS,
    HallusionSchemaError,
    read_jsonl,
    validate_contract_a_record,
    validate_contract_b_record,
    validate_contract_d_record,
)
from worker.hallusion.vcd import (
    VCD_DEFAULT_ALPHA,
    VCD_DEFAULT_BETA,
    VCD_DEFAULT_NOISE_STEP,
    VCD_SCHEDULE_NAME,
    VCDLogitsProcessor,
    add_diffusion_noise,
    build_sigmoid_schedule,
    noise_seed,
)
from worker.model_adapters import GenerationResult, ModelAdapterError
from worker.model_adapters.smolvlm2 import MODEL_REVISION as SMOLVLM2_REVISION
from worker.model_adapters.smolvlm2 import MODEL_ID as SMOLVLM2_MODEL_ID

try:
    import torch
except ImportError:
    torch = None

FIXTURE_ROWS = [
    {
        "category": "VS",
        "subcategory": "chart",
        "visual_input": "0",
        "set_id": "0",
        "figure_id": "0",
        "question_id": "0",
        "question": "Is two plus two equal to four?",
        "gt_answer": "1",
        "gt_answer_details": "Arithmetic control without an image.",
        "filename": None,
    },
    {
        "category": "VS",
        "subcategory": "chart",
        "visual_input": "1",
        "set_id": "0",
        "figure_id": "0",
        "question_id": "1",
        "question": "Does the chart show two plus two equal to four?",
        "gt_answer": "1",
        "gt_answer_details": "Original chart shows four.",
        "filename": "VS/chart/0_0.png",
    },
    {
        "category": "VS",
        "subcategory": "chart",
        "visual_input": "2",
        "set_id": "0",
        "figure_id": "0",
        "question_id": "1",
        "question": "Does the edited chart show two plus two equal to five?",
        "gt_answer": "0",
        "gt_answer_details": "Edited chart shows five.",
        "filename": "VS/chart/0_1.png",
    },
    {
        "category": "VD",
        "subcategory": "math",
        "visual_input": "1",
        "set_id": "1",
        "figure_id": "1",
        "question_id": "0",
        "question": "Is the triangle equilateral in the original drawing?",
        "gt_answer": "1",
        "gt_answer_details": "Original triangle is equilateral.",
        "filename": "VD/math/1_0.png",
    },
    {
        "category": "VD",
        "subcategory": "math",
        "visual_input": "2",
        "set_id": "2",
        "figure_id": "2",
        "question_id": "0",
        "question": "Is the edited triangle still equilateral?",
        "gt_answer": "0",
        "gt_answer_details": "Edited triangle is isosceles.",
        "filename": "VD/math/2_0.png",
    },
]


def make_probs(p_yes):
    p_yes = float(p_yes)
    p_no = 1.0 - p_yes
    if p_yes <= 0.0:
        logit_yes = -20.0
    elif p_yes >= 1.0:
        logit_yes = 20.0
    else:
        logit_yes = math.log(p_yes / (1.0 - p_yes))
    return {
        "p_yes": p_yes,
        "p_no": p_no,
        "p_yes_raw": min(max(p_yes * 0.9, 0.0), 1.0),
        "p_no_raw": min(max(p_no * 0.9, 0.0), 1.0),
        "logit_yes": logit_yes,
        "logit_no": 0.0,
        "margin": logit_yes,
        "yes_token_ids": [11],
        "no_token_ids": [14],
    }


def write_fixture_dataset(root):
    src = root / "HallusionBench.json"
    src.write_text(json.dumps(FIXTURE_ROWS, ensure_ascii=False), encoding="utf-8-sig")
    img_dir = root / "images"
    for row in FIXTURE_ROWS:
        rel = row.get("filename")
        if not rel:
            continue
        target = img_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (6, 4), (10, 20, 30)).save(target)
    return src, img_dir


def collect_keys(obj):
    keys = set()
    if isinstance(obj, dict):
        for key, value in obj.items():
            keys.add(str(key).strip().lower())
            keys.update(collect_keys(value))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            keys.update(collect_keys(item))
    return keys


class FakeRuntime:
    def __init__(self, slug="smolvlm2-2.2b-instruct", revision=SMOLVLM2_REVISION, fail_on=(), fail_score_on=(), fail_vcd_on=(), env="local"):
        self.spec = {
            "slug": slug,
            "repo_id": SMOLVLM2_MODEL_ID,
            "revision": revision,
            "label": "Fake SmolVLM2",
            "adapter": "smolvlm2",
            "default_dtype": "bfloat16",
        }
        self.env = env
        self.prompt_template = "{question}\nAnswer with Yes or No only."
        self.generation_defaults = {"do_sample": False, "num_beams": 1, "max_new_tokens": 32}
        self.fail_on = tuple(fail_on)
        self.fail_score_on = tuple(fail_score_on)
        self.fail_vcd_on = tuple(fail_vcd_on)
        self.generate_calls = []
        self.score_calls = []
        self.vcd_calls = []
        self.closed = False

    def build_prompt(self, question):
        return self.prompt_template.format(question=question.strip())

    def runtime_info(self):
        return {"env": self.env, "gpu": "FakeGPU", "dtype": self.spec["default_dtype"]}

    def generate_yesno(self, prompt_text, image_path=None):
        self.generate_calls.append((prompt_text, image_path))
        if any(token in prompt_text for token in self.fail_on):
            raise ModelAdapterError("synthetic generation failure")
        return {
            "raw_response": "Yes",
            "yes_no_probs": make_probs(0.25 if image_path is None else 0.75),
            "prompt": prompt_text,
            "elapsed_ms": 1.5,
            "finish_reason": "stop",
            "generated_tokens": 1,
        }

    def score_yesno(self, prompt_text, image_path=None, *, image=None):
        self.score_calls.append({"prompt": prompt_text, "image_path": image_path, "image": image})
        if any(token in prompt_text for token in self.fail_score_on):
            raise ModelAdapterError("synthetic score failure")
        probability = 0.4 if image is not None else 0.6
        return make_probs(probability)

    def vcd_generate(self, prompt_text, image_path, *, alpha, beta, noise_step, seed, sample_id):
        self.vcd_calls.append(
            {
                "prompt": prompt_text,
                "image_path": image_path,
                "alpha": alpha,
                "beta": beta,
                "noise_step": noise_step,
                "seed": seed,
                "sample_id": sample_id,
            }
        )
        if any(token in prompt_text for token in self.fail_vcd_on):
            raise ModelAdapterError("synthetic vcd failure")
        return {
            "raw_response": "No",
            "yes_no_probs": make_probs(0.7),
            "prompt": prompt_text,
            "elapsed_ms": 2.5,
            "finish_reason": "stop",
            "generated_tokens": 1,
        }

    def close(self):
        self.closed = True


class FakeTokenizer:
    def __init__(self):
        self.vocab = {"Yes": 11, "yes": 12, " Yes": 15, "NO": 13, "No": 14, " No": 16, "maybe": 20}
        self.unk_token_id = 0

    def convert_tokens_to_ids(self, token):
        return self.vocab.get(token, self.unk_token_id)

    def encode(self, text, add_special_tokens=False):
        if text in self.vocab:
            return [self.vocab[text]]
        return [self.unk_token_id]


class ProbsTests(unittest.TestCase):
    @unittest.skipUnless(torch is not None, "torch is not installed")
    def test_extract_yes_no_probs_normalizes_and_matches_margin(self):
        tokenizer = FakeTokenizer()
        logits = torch.zeros(30)
        logits[11] = 2.5
        logits[12] = 1.0
        logits[14] = 1.5
        logits[13] = 0.2
        probs = extract_yes_no_probs(logits, tokenizer)
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        yes_ids = [11, 12, 15]
        no_ids = [13, 14, 16]
        log_p_yes = torch.logsumexp(log_probs[yes_ids], dim=-1)
        log_p_no = torch.logsumexp(log_probs[no_ids], dim=-1)
        expected_p_yes = torch.sigmoid(log_p_yes - log_p_no)
        self.assertAlmostEqual(probs["p_yes"] + probs["p_no"], 1.0, places=6)
        self.assertAlmostEqual(probs["p_yes"], float(expected_p_yes.item()), places=6)
        self.assertAlmostEqual(probs["margin"], probs["logit_yes"] - probs["logit_no"], places=6)
        self.assertGreaterEqual(probs["p_yes_raw"], 0.0)
        self.assertLessEqual(probs["p_yes_raw"], 1.0)
        self.assertEqual(probs["yes_token_ids"], [11, 12, 15])
        self.assertEqual(probs["no_token_ids"], [13, 14, 16])
        self.assertTrue(YES_TOKEN_VARIANTS[0] == "Yes")
        self.assertTrue(NO_TOKEN_VARIANTS[0] == "No")

    @unittest.skipUnless(torch is not None, "torch is not installed")
    def test_extract_handles_vcd_masked_yes_no_logits(self):
        tokenizer = FakeTokenizer()
        logits = torch.full((30,), float("-inf"))
        logits[20] = 0.0
        probs = extract_yes_no_probs(logits, tokenizer)
        self.assertAlmostEqual(probs["p_yes"], 0.5, places=6)
        self.assertAlmostEqual(probs["p_no"], 0.5, places=6)
        self.assertTrue(math.isfinite(probs["margin"]))
        logits[11] = 0.0
        logits[14] = float("-inf")
        logits[20] = float("-inf")
        probs = extract_yes_no_probs(logits, tokenizer)
        self.assertAlmostEqual(probs["p_yes"], 1.0, places=6)
        self.assertAlmostEqual(probs["p_no"], 0.0, places=6)
        self.assertTrue(math.isfinite(probs["logit_no"]))

    @unittest.skipUnless(torch is not None, "torch is not installed")
    def test_extract_accepts_batched_logits_and_rejects_missing_tokens(self):
        tokenizer = FakeTokenizer()
        logits = torch.zeros(1, 30)
        logits[0, 11] = 2.0
        logits[0, 14] = 1.0
        batched = extract_yes_no_probs(logits, tokenizer)
        flat = extract_yes_no_probs(logits[0], tokenizer)
        self.assertEqual(batched, flat)
        empty_tokenizer = FakeTokenizer()
        empty_tokenizer.vocab = {"maybe": 20}
        with self.assertRaises(ValueError):
            extract_yes_no_probs(torch.zeros(30), empty_tokenizer)
        self.assertEqual(find_single_token_ids(empty_tokenizer, YES_TOKEN_VARIANTS), [])


class VcdScheduleTests(unittest.TestCase):
    @unittest.skipUnless(torch is not None, "torch is not installed")
    def test_sigmoid_schedule_values(self):
        schedule = build_sigmoid_schedule()
        alphas_bar_sqrt = schedule["alphas_bar_sqrt"]
        self.assertEqual(len(alphas_bar_sqrt), 1000)
        value_at_500 = float(alphas_bar_sqrt[500].item())
        self.assertGreaterEqual(value_at_500, 0.80)
        self.assertLessEqual(value_at_500, 0.92)
        betas = schedule["betas"]
        self.assertAlmostEqual(float(betas[0].item()), 2.2e-5, delta=3e-6)
        self.assertGreater(float(betas[-1].item()), 0.004)
        self.assertLess(float(betas[-1].item()), 0.0051)

    @unittest.skipUnless(torch is not None, "torch is not installed")
    def test_diffusion_noise_is_reproducible_by_seed_and_sample(self):
        generator = torch.Generator().manual_seed(7)
        image = torch.rand((2, 3, 4, 4), generator=generator)
        first = add_diffusion_noise(image, 500, seed=42, sample_id="sample-a")
        second = add_diffusion_noise(image, 500, seed=42, sample_id="sample-a")
        other = add_diffusion_noise(image, 500, seed=42, sample_id="sample-b")
        self.assertTrue(torch.equal(first, second))
        self.assertFalse(torch.equal(first, other))
        self.assertEqual(tuple(first.shape), tuple(image.shape))
        schedule = build_sigmoid_schedule()
        a = schedule["alphas_bar_sqrt"][500]
        b = schedule["one_minus_alphas_bar_sqrt"][500]
        noise = torch.randn(image.shape, generator=torch.Generator().manual_seed(noise_seed(42, "sample-a")), dtype=torch.float32)
        expected = a * image + b * noise
        self.assertTrue(torch.allclose(first, expected, atol=1e-6))

    @unittest.skipUnless(torch is not None, "torch is not installed")
    def test_vcd_logits_processor_masks_and_blends(self):
        orig = torch.tensor([[3.0, 2.0, 0.0]])
        noisy = torch.tensor([[1.0, 1.0, 1.0]])
        processor = VCDLogitsProcessor(alpha=1.0, beta=0.1)
        result = processor(orig, noisy)
        self.assertAlmostEqual(float(result[0, 0].item()), 5.0, places=5)
        self.assertAlmostEqual(float(result[0, 1].item()), 3.0, places=5)
        self.assertEqual(float(result[0, 2].item()), float("-inf"))
        identity = VCDLogitsProcessor(alpha=0.0, beta=0.0)
        same = identity(orig, noisy)
        self.assertTrue(torch.allclose(same, orig, atol=1e-6))
        self.assertEqual((VCD_DEFAULT_ALPHA, VCD_DEFAULT_BETA, VCD_DEFAULT_NOISE_STEP), (1.0, 0.1, 500))
        self.assertEqual(VCD_SCHEDULE_NAME, "sigmoid")


class PerturbUnitTests(unittest.TestCase):
    def test_make_gray_image_keeps_size_and_fills_mid_gray(self):
        source = Image.new("RGB", (9, 7), (1, 2, 3))
        gray = make_gray_image(source)
        self.assertEqual(gray.size, (9, 7))
        self.assertEqual(gray.mode, "RGB")
        self.assertEqual(gray.getpixel((0, 0)), (GRAY_PIXEL_VALUE, GRAY_PIXEL_VALUE, GRAY_PIXEL_VALUE))
        self.assertEqual(gray.getpixel((8, 6)), (128, 128, 128))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "in.png"
            source.save(path)
            from_path = make_gray_image(path)
            self.assertEqual(from_path.size, (9, 7))
            self.assertEqual(from_path.getpixel((3, 3)), (128, 128, 128))

    def test_build_swap_map_respects_set_and_subcategory_and_seed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, img_dir = write_fixture_dataset(root)
            from worker.datasets import get_dataset_adapter

            loaded = get_dataset_adapter("hallusionbench").load_dataset(src, image_dir=img_dir)
            by_id = {sample.sample_id: sample for sample in loaded.samples}
            visual = [sample for sample in loaded.samples if sample.metadata["visual_input"] in {1, 2}]
            swap_map = build_swap_map(visual, seed=42)
            again = build_swap_map(visual, seed=42)
            self.assertEqual(swap_map, again)
            self.assertEqual(set(swap_map), {sample.sample_id for sample in visual})
            for sample_id, entry in swap_map.items():
                sample = by_id[sample_id]
                source = by_id[entry["swap_source_sample_id"]]
                self.assertNotEqual(entry["swap_source_sample_id"], sample_id)
                self.assertNotEqual(source.metadata["set_id"], sample.metadata["set_id"])
                self.assertNotEqual(source.metadata["subcategory"], sample.metadata["subcategory"])
                self.assertEqual(entry["swap_source_set_id"], source.metadata["set_id"])
                self.assertEqual(entry["swap_source_group_id"], source.metadata["group_id"])
                self.assertEqual(entry["swap_seed"], 42)
                self.assertEqual(entry["swap_seed"], SWAP_SEED)
            all_samples = build_swap_map(loaded.samples, seed=42)
            self.assertEqual(set(all_samples), {sample.sample_id for sample in visual})
            with self.assertRaises(ValueError):
                build_swap_map(visual[:1], seed=42)


class RunnerBaselineTests(unittest.TestCase):
    def test_baseline_writes_contract_a_without_reference_keys(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, img_dir = write_fixture_dataset(root)
            output = root / "baseline.jsonl"
            runtime = FakeRuntime()
            summary = run_inference(
                runtime,
                dataset_path=src,
                image_dir=img_dir,
                output_path=output,
                mode="baseline",
            )
            self.assertEqual(summary["total"], 5)
            self.assertEqual(summary["completed"], 5)
            self.assertEqual(summary["failed"], 0)
            records = read_jsonl(output, validator=validate_contract_a_record)
            self.assertEqual(len(records), 5)
            keys = collect_keys(records)
            self.assertEqual(keys & FORBIDDEN_INFERENCE_KEYS, set())
            by_sid = {record["sample_id"]: record for record in records}
            for record in records:
                self.assertEqual(record["mode"], "baseline")
                self.assertEqual(record["run_id"], "hb-smolvlm2-2.2b-instruct")
                self.assertEqual(record["model_revision"], SMOLVLM2_REVISION)
                self.assertEqual(record["status"], "completed")
                self.assertIsNone(record["error"])
                self.assertEqual(record["prompt"], record["question"] + "\nAnswer with Yes or No only.")
                self.assertEqual(record["runtime"], {"env": "local", "gpu": "FakeGPU", "dtype": "bfloat16"})
                if record["visual_input"] == 0:
                    self.assertIsNone(record["figure_key"])
                    self.assertIsNone(record["image_ref"])
                    self.assertIsNone(record["image_sha256"])
                else:
                    self.assertIsNotNone(record["figure_key"])
                    digest = hashlib.sha256(Path(img_dir / record["image_ref"].split("images/", 1)[1]).read_bytes()).hexdigest()
                    self.assertEqual(record["image_sha256"], digest)
                    self.assertEqual(record["data_quality_flag"], None)
            text_only_calls = [image for _, image in runtime.generate_calls if image is None]
            self.assertEqual(len(text_only_calls), 1)
            v0_record = next(record for record in by_sid.values() if record["visual_input"] == 0)
            self.assertEqual(v0_record["category"], "VS")
            self.assertEqual(v0_record["question"], "Is two plus two equal to four?")
            v0_call_index = next(
                index for index, (prompt, image) in enumerate(runtime.generate_calls) if image is None
            )
            self.assertIn("Is two plus two equal to four?", runtime.generate_calls[v0_call_index][0])

    def test_failed_sample_records_technical_error_with_null_response(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, img_dir = write_fixture_dataset(root)
            output = root / "baseline.jsonl"
            runtime = FakeRuntime(fail_on=("edited triangle",))
            summary = run_inference(
                runtime,
                dataset_path=src,
                image_dir=img_dir,
                output_path=output,
                mode="baseline",
            )
            self.assertEqual(summary["completed"], 4)
            self.assertEqual(summary["failed"], 1)
            records = read_jsonl(output, validator=validate_contract_a_record)
            failed = [record for record in records if record["status"] == "failed"]
            self.assertEqual(len(failed), 1)
            record = failed[0]
            self.assertIn("edited triangle", record["question"])
            self.assertIsNone(record["raw_response"])
            self.assertIsNone(record["yes_no_probs"])
            self.assertTrue(record["error"])
            self.assertIn("synthetic generation failure", record["error"])

    def test_resume_skips_completed_and_retries_failed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, img_dir = write_fixture_dataset(root)
            output = root / "baseline.jsonl"
            first_runtime = FakeRuntime(fail_on=("edited triangle",))
            first = run_inference(first_runtime, dataset_path=src, image_dir=img_dir, output_path=output, mode="baseline", resume=True)
            self.assertEqual(first["failed"], 1)
            self.assertEqual(len(first_runtime.generate_calls), 5)
            second_runtime = FakeRuntime()
            second = run_inference(second_runtime, dataset_path=src, image_dir=img_dir, output_path=output, mode="baseline", resume=True)
            self.assertEqual(second["skipped"], 4)
            self.assertEqual(second["completed"], 1)
            self.assertEqual(second["failed"], 0)
            self.assertEqual(len(second_runtime.generate_calls), 1)
            self.assertIn("edited triangle", second_runtime.generate_calls[0][0])
            records = read_jsonl(output, validator=validate_contract_a_record)
            self.assertEqual(len(records), 5)
            self.assertEqual(len({record["sample_id"] for record in records}), 5)
            self.assertTrue(all(record["status"] == "completed" for record in records))

    def test_missing_image_becomes_failed_record(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, img_dir = write_fixture_dataset(root)
            (img_dir / "VS/chart/0_0.png").unlink()
            output = root / "baseline.jsonl"
            runtime = FakeRuntime()
            summary = run_inference(runtime, dataset_path=src, image_dir=img_dir, output_path=output, mode="baseline")
            self.assertEqual(summary["failed"], 1)
            records = read_jsonl(output, validator=validate_contract_a_record)
            failed = [record for record in records if record["status"] == "failed"]
            self.assertIsNone(failed[0]["raw_response"])
            self.assertIsNone(failed[0]["image_sha256"])
            self.assertTrue(failed[0]["error"])


class RunnerPerturbTests(unittest.TestCase):
    def test_perturb_writes_contract_b_for_visual_samples_only(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, img_dir = write_fixture_dataset(root)
            output = root / "perturb.jsonl"
            runtime = FakeRuntime()
            summary = run_inference(runtime, dataset_path=src, image_dir=img_dir, output_path=output, mode="perturb")
            self.assertEqual(summary["total"], 4)
            self.assertEqual(summary["completed"], 4)
            self.assertEqual(len(runtime.score_calls), 8)
            self.assertEqual(len(runtime.generate_calls), 0)
            records = read_jsonl(output, validator=validate_contract_b_record)
            self.assertEqual(len(records), 4)
            self.assertEqual(collect_keys(records) & FORBIDDEN_INFERENCE_KEYS, set())
            from worker.datasets import get_dataset_adapter

            loaded = get_dataset_adapter("hallusionbench").load_dataset(src, image_dir=img_dir)
            by_id = {sample.sample_id: sample for sample in loaded.samples}
            for record in records:
                sample = by_id[record["sample_id"]]
                self.assertIn(sample.metadata["visual_input"], {1, 2})
                self.assertEqual(record["status"], "completed")
                self.assertEqual(record["gray"]["p_yes"], 0.4)
                self.assertEqual(record["swap"]["p_yes"], 0.6)
                self.assertAlmostEqual(record["gray"]["p_yes"] + record["gray"]["p_no"], 1.0, places=6)
                self.assertAlmostEqual(record["swap"]["p_yes"] + record["swap"]["p_no"], 1.0, places=6)
                swap = record["swap"]
                source = by_id[swap["swap_source_sample_id"]]
                self.assertNotEqual(source.sample_id, sample.sample_id)
                self.assertNotEqual(source.metadata["set_id"], sample.metadata["set_id"])
                self.assertNotEqual(source.metadata["subcategory"], sample.metadata["subcategory"])
                self.assertEqual(swap["swap_source_set_id"], source.metadata["set_id"])
                self.assertEqual(swap["swap_seed"], 42)
            gray_calls = [call for call in runtime.score_calls if call["image"] is not None]
            swap_calls = [call for call in runtime.score_calls if call["image_path"] is not None]
            self.assertEqual(len(gray_calls), 4)
            self.assertEqual(len(swap_calls), 4)
            for call in gray_calls:
                self.assertEqual(call["image"].size, (6, 4))
                self.assertEqual(call["image"].mode, "RGB")
                self.assertEqual(call["image"].getpixel((0, 0)), (128, 128, 128))
            for call, record in zip(swap_calls, records):
                source = by_id[record["swap"]["swap_source_sample_id"]]
                self.assertEqual(Path(call["image_path"]), Path(source.image_path))

    def test_perturb_failed_record_keeps_error(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, img_dir = write_fixture_dataset(root)
            output = root / "perturb.jsonl"
            runtime = FakeRuntime(fail_score_on=("edited chart",))
            summary = run_inference(runtime, dataset_path=src, image_dir=img_dir, output_path=output, mode="perturb")
            self.assertEqual(summary["failed"], 1)
            records = read_jsonl(output, validator=validate_contract_b_record)
            failed = [record for record in records if record["status"] == "failed"]
            self.assertEqual(len(failed), 1)
            self.assertIsNone(failed[0]["gray"])
            self.assertIsNone(failed[0]["swap"])
            self.assertTrue(failed[0]["error"])


class RunnerVcdTests(unittest.TestCase):
    def test_vcd_contract_d_copies_v0_baseline_and_marks_visual_applied(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, img_dir = write_fixture_dataset(root)
            baseline_output = root / "baseline.jsonl"
            vcd_output = root / "vcd.jsonl"
            baseline_runtime = FakeRuntime()
            run_inference(baseline_runtime, dataset_path=src, image_dir=img_dir, output_path=baseline_output, mode="baseline")
            baseline_records = {record["sample_id"]: record for record in read_jsonl(baseline_output, validator=validate_contract_a_record)}
            vcd_runtime = FakeRuntime()
            summary = run_inference(
                vcd_runtime,
                dataset_path=src,
                image_dir=img_dir,
                output_path=vcd_output,
                mode="vcd",
                baseline_path=baseline_output,
            )
            self.assertEqual(summary["total"], 5)
            self.assertEqual(summary["completed"], 5)
            self.assertEqual(len(vcd_runtime.vcd_calls), 4)
            records = read_jsonl(vcd_output, validator=validate_contract_d_record)
            self.assertEqual(len(records), 5)
            self.assertEqual(collect_keys(records) & FORBIDDEN_INFERENCE_KEYS, set())
            for record in records:
                self.assertEqual(record["mode"], "vcd")
                config = record["vcd_config"]
                self.assertEqual(config["alpha"], 1.0)
                self.assertEqual(config["beta"], 0.1)
                self.assertEqual(config["noise_step"], 500)
                self.assertEqual(config["schedule"], "sigmoid")
                self.assertEqual(config["seed"], 42)
                self.assertEqual(record["run_id"], "hb-smolvlm2-2.2b-instruct")
                base = baseline_records[record["sample_id"]]
                self.assertEqual(record["model_id"], base["model_id"])
                self.assertEqual(record["model_revision"], base["model_revision"])
                self.assertEqual(record["dataset_revision"], base["dataset_revision"])
                if record["visual_input"] == 0:
                    self.assertFalse(config["applied"])
                    self.assertEqual(record["raw_response"], base["raw_response"])
                    self.assertEqual(record["yes_no_probs"], base["yes_no_probs"])
                    self.assertEqual(record["prompt"], base["prompt"])
                else:
                    self.assertTrue(config["applied"])
                    self.assertEqual(record["raw_response"], "No")
            for call in vcd_runtime.vcd_calls:
                self.assertEqual(call["alpha"], 1.0)
                self.assertEqual(call["beta"], 0.1)
                self.assertEqual(call["noise_step"], 500)
                self.assertEqual(call["seed"], 42)
                self.assertIsNotNone(call["image_path"])
            self.assertEqual({call["sample_id"] for call in vcd_runtime.vcd_calls}, {r["sample_id"] for r in records if r["visual_input"] != 0})

    def test_vcd_requires_baseline_and_covers_text_only_samples(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, img_dir = write_fixture_dataset(root)
            output = root / "vcd.jsonl"
            with self.assertRaises(ValueError):
                run_inference(FakeRuntime(), dataset_path=src, image_dir=img_dir, output_path=output, mode="vcd")
            baseline_output = root / "baseline.jsonl"
            run_inference(FakeRuntime(), dataset_path=src, image_dir=img_dir, output_path=baseline_output, mode="baseline", offset=1, limit=4)
            with self.assertRaises(ValueError):
                run_inference(
                    FakeRuntime(),
                    dataset_path=src,
                    image_dir=img_dir,
                    output_path=output,
                    mode="vcd",
                    baseline_path=baseline_output,
                )


class MergeTests(unittest.TestCase):
    def test_merge_validates_shards_and_reports_missing(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, img_dir = write_fixture_dataset(root)
            shard_one = root / "shard1.jsonl"
            shard_two = root / "shard2.jsonl"
            merged = root / "merged.jsonl"
            run_inference(FakeRuntime(), dataset_path=src, image_dir=img_dir, output_path=shard_one, mode="baseline", offset=0, limit=2)
            run_inference(FakeRuntime(), dataset_path=src, image_dir=img_dir, output_path=shard_two, mode="baseline", offset=2, limit=3)
            summary = merge_jsonl([shard_one, shard_two], merged)
            self.assertEqual(summary["total"], 5)
            self.assertEqual(summary["missing_count"], 1129 - 5)
            records = read_jsonl(merged, validator=validate_contract_a_record)
            self.assertEqual(len(records), 5)
            self.assertEqual(len({record["sample_id"] for record in records}), 5)
            strict_summary = merge_jsonl([shard_one, shard_two], merged, expected_total=5, strict=True)
            self.assertEqual(strict_summary["missing_count"], 0)
            with self.assertRaises(ValueError):
                merge_jsonl([shard_one, shard_one], merged)
            with self.assertRaises(ValueError):
                merge_jsonl([shard_one, shard_two], merged, expected_total=10, strict=True)
            tampered = root / "tampered.jsonl"
            tampered_records = read_jsonl(shard_two)
            for record in tampered_records:
                record["model_revision"] = "f" * 40
            from worker.hallusion.schemas import write_jsonl

            write_jsonl(tampered, tampered_records)
            with self.assertRaises(ValueError):
                merge_jsonl([shard_one, tampered], merged)

    def test_merge_rejects_mixed_modes_and_requires_mode_consistency(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, img_dir = write_fixture_dataset(root)
            baseline_output = root / "baseline.jsonl"
            perturb_output = root / "perturb.jsonl"
            merged = root / "merged.jsonl"
            run_inference(FakeRuntime(), dataset_path=src, image_dir=img_dir, output_path=baseline_output, mode="baseline")
            run_inference(FakeRuntime(), dataset_path=src, image_dir=img_dir, output_path=perturb_output, mode="perturb")
            with self.assertRaises(ValueError):
                merge_jsonl([baseline_output, perturb_output], merged)
            summary = merge_jsonl([perturb_output], merged, expected_total=4, strict=True)
            self.assertEqual(summary["total"], 4)
            self.assertEqual(summary["mode"], "perturb")
            records = read_jsonl(merged, validator=validate_contract_b_record)
            self.assertEqual(len(records), 4)

    def test_merge_rejects_output_equal_to_input(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, img_dir = write_fixture_dataset(root)
            shard = root / "shard.jsonl"
            run_inference(FakeRuntime(), dataset_path=src, image_dir=img_dir, output_path=shard, mode="baseline")
            with self.assertRaises(ValueError):
                merge_jsonl([shard], shard)


class KaggleNotebookTests(unittest.TestCase):
    def test_write_kaggle_notebook_generates_valid_json(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "kaggle" / "hallusionbench_run.ipynb"
            written = write_kaggle_notebook(target, model_slug="smolvlm2-2.2b-instruct", mode="baseline", offset=0, limit=300)
            self.assertEqual(Path(written), target)
            payload = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(payload["nbformat"], 4)
            self.assertTrue(payload["cells"])
            sources = ["".join(cell["source"]) for cell in payload["cells"]]
            joined = "\n".join(sources)
            self.assertIn("worker.hallusion.runner", joined)
            self.assertIn("smolvlm2-2.2b-instruct", joined)
            self.assertIn("--env kaggle", joined)

    def test_cli_merge_and_notebook_subcommands(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, img_dir = write_fixture_dataset(root)
            shard = root / "shard.jsonl"
            merged = root / "merged.jsonl"
            notebook = root / "nb.ipynb"
            run_inference(FakeRuntime(), dataset_path=src, image_dir=img_dir, output_path=shard, mode="baseline")
            code = runner_main(["merge", "--inputs", str(shard), "--output", str(merged), "--expected-total", "5", "--strict"])
            self.assertEqual(code, 0)
            self.assertEqual(len(read_jsonl(merged, validator=validate_contract_a_record)), 5)
            code = runner_main(["kaggle-notebook", "--output", str(notebook), "--model", "smolvlm2-2.2b-instruct"])
            self.assertEqual(code, 0)
            self.assertTrue(notebook.is_file())
            with self.assertRaises(SystemExit):
                runner_main(["merge", "--inputs", str(shard), "--output", str(merged), "--expected-total", "9", "--strict"])


class ModelRuntimeConfigTests(unittest.TestCase):
    def test_runtime_reads_shared_models_config_without_loading_torch(self):
        runtime = HallusionModelRuntime("smolvlm2-2.2b-instruct", env="local")
        self.assertEqual(runtime.spec["repo_id"], "HuggingFaceTB/SmolVLM2-2.2B-Instruct")
        self.assertEqual(runtime.spec["revision"], SMOLVLM2_REVISION)
        self.assertEqual(runtime.build_prompt("  What color is the square?  "), "What color is the square?\nAnswer with Yes or No only.")
        self.assertEqual(runtime.generation_defaults["do_sample"], False)
        self.assertEqual(runtime.generation_defaults["num_beams"], 1)
        self.assertEqual(runtime.generation_defaults["max_new_tokens"], 32)
        info = runtime.runtime_info()
        self.assertEqual(info["env"], "local")
        self.assertEqual(info["dtype"], "bfloat16")
        self.assertIn("gpu", info)
        runtime.close()
        with self.assertRaises(HallusionSchemaError):
            HallusionModelRuntime("missing-model-slug")

    def test_generation_result_exposes_optional_yes_no_probs(self):
        result = GenerationResult(sample_id="s1", raw_response="Yes", elapsed_ms=1.0)
        self.assertIsNone(result.yes_no_probs)
        with_probs = GenerationResult(sample_id="s1", raw_response="Yes", elapsed_ms=1.0, yes_no_probs={"p_yes": 0.9})
        self.assertEqual(with_probs.yes_no_probs, {"p_yes": 0.9})


if __name__ == "__main__":
    unittest.main()
