import contextlib
import copy
import hashlib
import json
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

try:
    from PIL import Image
except ImportError:
    Image = None

from worker.hallusion.fixtures import build_fixture_contract_d
from worker.hallusion.ocr_check import OcrLine
from worker.hallusion.model_runtime import (
    IMAGE_CACHE_MAXSIZE,
    HallusionModelRuntime,
    _AutoHFAdapter,
    build_mirrored_prompt,
    build_pa2_ocr_grounded_prompt,
    clear_image_cache,
    image_cache_info,
)
from worker.hallusion.perturb import GRAY_PIXEL_VALUE, SWAP_SEED, build_swap_map, make_gray_image
from worker.hallusion.probs import (
    NO_TOKEN_VARIANTS,
    YES_TOKEN_VARIANTS,
    average_yes_no_probs,
    extract_yes_no_probs,
    find_single_token_ids,
)
from worker.hallusion.runner import (
    _extract_pa2_ocr_lines,
    _load_sample_ids_file,
    _sha256_file,
    audit_outputs,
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
    validate_pa2_record,
    write_jsonl,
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
    vcd_one_step_shared,
)
from worker.model_adapters import GenerationRequest, GenerationResult, ModelAdapterError, ModelInputError
from worker.model_adapters.mmhal_models import MMHAL_MODELS, MMHalModel, MMHalModelAdapter
from worker.model_adapters.smolvlm2 import MODEL_REVISION as SMOLVLM2_REVISION
from worker.model_adapters.smolvlm2 import MODEL_ID as SMOLVLM2_MODEL_ID
from worker.model_adapters.smolvlm2 import SmolVLM2Adapter, SmolVLM2Config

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


FIXTURE_DEV_SAMPLE_IDS = [
    "hb-VS-chart-0-0-0-v0",
    "hb-VS-chart-0-0-1-v1",
    "hb-VS-chart-0-0-1-v2",
]
FIXTURE_TEST_SAMPLE_IDS = [
    "hb-VD-math-1-1-0-v1",
    "hb-VD-math-2-2-0-v2",
]


def write_fixture_splits(root):
    path = root / "splits.json"
    payload = {
        "schema_version": "1.0",
        "seed": 42,
        "dev_ratio": 0.3,
        "dev_group_ids": ["VS-chart-0"],
        "test_group_ids": ["VD-math-1", "VD-math-2"],
        "group_to_split": {"VS-chart-0": "dev", "VD-math-1": "test", "VD-math-2": "test"},
        "sample_to_split": {
            **{sample_id: "dev" for sample_id in FIXTURE_DEV_SAMPLE_IDS},
            **{sample_id: "test" for sample_id in FIXTURE_TEST_SAMPLE_IDS},
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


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
        self.vcd_fast_calls = []
        self.sym_pilot_calls = []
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

    def vcd_fast_generate(self, prompt_text, image_path, *, alpha, beta, noise_step, seed, sample_id):
        self.vcd_fast_calls.append(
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
            raise ModelAdapterError("synthetic vcd_fast failure")
        return {
            "raw_response": "Yes",
            "yes_no_probs": make_probs(0.65),
            "prompt": prompt_text,
            "elapsed_ms": 1.25,
            "finish_reason": "stop",
            "generated_tokens": 1,
        }

    def sym_pilot_yesno(self, prompt_text, image_path=None, *, image=None):
        self.sym_pilot_calls.append({"prompt": prompt_text, "image_path": image_path, "image": image})
        if any(token in prompt_text for token in self.fail_score_on):
            raise ModelAdapterError("synthetic sym_pilot failure")
        mirrored = prompt_text.replace("Yes or No", "No or Yes")
        first = make_probs(0.3)
        second = make_probs(0.7)
        combined = average_yes_no_probs((first, second))
        return {
            "raw_response": "Yes" if combined["p_yes"] >= 0.5 else "No",
            "yes_no_probs": combined,
            "prompt": mirrored,
            "elapsed_ms": 1.75,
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


class FakeBPETokenizer:
    def __init__(self):
        self.vocab = {
            "Yes": 11,
            "yes": 12,
            " Yes": 15,
            " yes": 16,
            "YES": 17,
            "No": 14,
            "no": 18,
            " No": 19,
            " no": 20,
            "NO": 21,
        }
        self.unk_token_id = 0

    def convert_tokens_to_ids(self, token):
        if token.startswith(" "):
            return None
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

    def test_find_single_token_ids_uses_bpe_encode_for_leading_space_variants(self):
        tokenizer = FakeBPETokenizer()
        yes_ids = find_single_token_ids(tokenizer, YES_TOKEN_VARIANTS)
        no_ids = find_single_token_ids(tokenizer, NO_TOKEN_VARIANTS)
        self.assertEqual(yes_ids, [11, 12, 15, 16, 17])
        self.assertEqual(no_ids, [14, 18, 19, 20, 21])
        self.assertIn(15, yes_ids)
        self.assertIn(16, yes_ids)
        self.assertIn(19, no_ids)
        self.assertIn(20, no_ids)

    @unittest.skipUnless(torch is not None, "torch is not installed")
    def test_extract_includes_leading_space_bpe_tokens(self):
        tokenizer = FakeBPETokenizer()
        logits = torch.zeros(30)
        logits[15] = 3.0
        logits[19] = 1.0
        probs = extract_yes_no_probs(logits, tokenizer)
        self.assertEqual(probs["yes_token_ids"], [11, 12, 15, 16, 17])
        self.assertEqual(probs["no_token_ids"], [14, 18, 19, 20, 21])
        expected = torch.log_softmax(logits.float(), dim=-1)
        yes_log = torch.logsumexp(expected[[11, 12, 15, 16, 17]], dim=-1)
        no_log = torch.logsumexp(expected[[14, 18, 19, 20, 21]], dim=-1)
        self.assertAlmostEqual(probs["p_yes"], float(torch.sigmoid(yes_log - no_log).item()), places=6)

    @unittest.skipUnless(torch is not None, "torch is not installed")
    def test_masked_vcd_logits_with_multiple_survivors_pass_contract_d(self):
        tokenizer = FakeTokenizer()
        logits = torch.full((30,), float("-inf"))
        logits[11] = 0.0
        logits[12] = 0.4
        logits[20] = 0.0
        probs = extract_yes_no_probs(logits, tokenizer)
        self.assertAlmostEqual(probs["logit_no"], -100.0, places=6)
        self.assertGreater(probs["p_yes"], 0.99)
        self.assertAlmostEqual(probs["margin"], probs["logit_yes"] - probs["logit_no"], places=9)
        record = copy.deepcopy(build_fixture_contract_d()[0])
        record["yes_no_probs"] = probs
        validated = validate_contract_d_record(record)
        self.assertAlmostEqual(validated["yes_no_probs"]["margin"], probs["margin"], places=9)
        self.assertEqual(validated["yes_no_probs"]["yes_token_ids"], [11, 12, 15])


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


@unittest.skipUnless(Image is not None, "PIL is not installed")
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


@unittest.skipUnless(Image is not None, "PIL is not installed")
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


@unittest.skipUnless(Image is not None, "PIL is not installed")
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


@unittest.skipUnless(Image is not None, "PIL is not installed")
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

    def test_vcd_forwards_custom_alpha_and_noise_step_to_runtime_and_records(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, img_dir = write_fixture_dataset(root)
            baseline_output = root / "baseline.jsonl"
            vcd_output = root / "vcd.jsonl"
            run_inference(
                FakeRuntime(),
                dataset_path=src,
                image_dir=img_dir,
                output_path=baseline_output,
                mode="baseline",
            )
            vcd_runtime = FakeRuntime()
            run_inference(
                vcd_runtime,
                dataset_path=src,
                image_dir=img_dir,
                output_path=vcd_output,
                mode="vcd",
                baseline_path=baseline_output,
                alpha=0.3,
                noise_step=300,
            )
            self.assertTrue(vcd_runtime.vcd_calls)
            for call in vcd_runtime.vcd_calls:
                self.assertEqual(call["alpha"], 0.3)
                self.assertEqual(call["noise_step"], 300)
            records = read_jsonl(vcd_output, validator=validate_contract_d_record)
            for record in records:
                self.assertEqual(record["vcd_config"]["alpha"], 0.3)
                self.assertEqual(record["vcd_config"]["noise_step"], 300)
                self.assertEqual(record["vcd_config"]["applied"], record["visual_input"] != 0)

    def test_split_dev_filters_baseline_and_vcd_alpha_pilot(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, img_dir = write_fixture_dataset(root)
            splits = write_fixture_splits(root)
            baseline_output = root / "baseline_dev.jsonl"
            vcd_output = root / "vcd_dev.jsonl"
            baseline_runtime = FakeRuntime()
            baseline_summary = run_inference(
                baseline_runtime,
                dataset_path=src,
                image_dir=img_dir,
                output_path=baseline_output,
                mode="baseline",
                split="dev",
                splits_path=splits,
            )
            self.assertEqual(baseline_summary["total"], 3)
            self.assertEqual(baseline_summary["split"], "dev")
            baseline_ids = [
                record["sample_id"]
                for record in read_jsonl(baseline_output, validator=validate_contract_a_record)
            ]
            self.assertEqual(baseline_ids, FIXTURE_DEV_SAMPLE_IDS)
            self.assertEqual(len(baseline_runtime.generate_calls), 3)

            vcd_runtime = FakeRuntime()
            vcd_summary = run_inference(
                vcd_runtime,
                dataset_path=src,
                image_dir=img_dir,
                output_path=vcd_output,
                mode="vcd",
                baseline_path=baseline_output,
                alpha=0.3,
                noise_step=300,
                split="dev",
                splits_path=splits,
            )
            self.assertEqual(vcd_summary["total"], 3)
            vcd_records = read_jsonl(vcd_output, validator=validate_contract_d_record)
            self.assertEqual([record["sample_id"] for record in vcd_records], FIXTURE_DEV_SAMPLE_IDS)
            self.assertTrue(set(record["sample_id"] for record in vcd_records).isdisjoint(FIXTURE_TEST_SAMPLE_IDS))
            for record in vcd_records:
                self.assertEqual(record["vcd_config"]["alpha"], 0.3)
                self.assertEqual(record["vcd_config"]["noise_step"], 300)
            self.assertEqual(
                {call["sample_id"] for call in vcd_runtime.vcd_calls},
                set(FIXTURE_DEV_SAMPLE_IDS[1:]),
            )

    def test_split_requires_splits_path_and_full_dataset_coverage(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, img_dir = write_fixture_dataset(root)
            splits = write_fixture_splits(root)
            output = root / "baseline.jsonl"
            with self.assertRaises(ValueError):
                run_inference(
                    FakeRuntime(),
                    dataset_path=src,
                    image_dir=img_dir,
                    output_path=output,
                    mode="baseline",
                    split="dev",
                )
            with self.assertRaises(ValueError):
                run_inference(
                    FakeRuntime(),
                    dataset_path=src,
                    image_dir=img_dir,
                    output_path=output,
                    mode="baseline",
                    splits_path=splits,
                )
            payload = json.loads(splits.read_text(encoding="utf-8"))
            payload["sample_to_split"].pop(FIXTURE_TEST_SAMPLE_IDS[-1])
            incomplete = root / "incomplete_splits.json"
            incomplete.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                run_inference(
                    FakeRuntime(),
                    dataset_path=src,
                    image_dir=img_dir,
                    output_path=output,
                    mode="baseline",
                    split="dev",
                    splits_path=incomplete,
                )

    def test_split_resume_rejects_records_outside_split(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, img_dir = write_fixture_dataset(root)
            splits = write_fixture_splits(root)
            output = root / "baseline.jsonl"
            run_inference(
                FakeRuntime(),
                dataset_path=src,
                image_dir=img_dir,
                output_path=output,
                mode="baseline",
            )
            with self.assertRaises(ValueError):
                run_inference(
                    FakeRuntime(),
                    dataset_path=src,
                    image_dir=img_dir,
                    output_path=output,
                    mode="baseline",
                    resume=True,
                    split="dev",
                    splits_path=splits,
                )
            records = read_jsonl(output, validator=validate_contract_a_record)
            self.assertEqual(len(records), 5)

    def test_cli_run_forwards_split_flags(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, img_dir = write_fixture_dataset(root)
            splits = write_fixture_splits(root)
            output = root / "baseline_cli.jsonl"
            runtime = FakeRuntime()
            with mock.patch("worker.hallusion.runner.HallusionModelRuntime", return_value=runtime):
                code = runner_main(
                    [
                        "run",
                        "--model",
                        "smolvlm2-2.2b-instruct",
                        "--mode",
                        "baseline",
                        "--dataset",
                        str(src),
                        "--image-dir",
                        str(img_dir),
                        "--output",
                        str(output),
                        "--split",
                        "dev",
                        "--splits",
                        str(splits),
                    ]
                )
            self.assertEqual(code, 0)
            self.assertTrue(runtime.closed)
            records = read_jsonl(output, validator=validate_contract_a_record)
            self.assertEqual([record["sample_id"] for record in records], FIXTURE_DEV_SAMPLE_IDS)


@unittest.skipUnless(Image is not None, "PIL is not installed")
class Qwen3RunnerParityTests(unittest.TestCase):
    def test_qwen3_runner_writes_qwen3_identity_and_forwards_vcd_flags(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, img_dir = write_fixture_dataset(root)
            baseline_output = root / "baseline.jsonl"
            vcd_output = root / "vcd.jsonl"
            qwen_runtime = HallusionModelRuntime("qwen3-vl-4b-instruct", env="local", device="cpu")
            runtime = FakeRuntime(slug="qwen3-vl-4b-instruct")
            runtime.spec = dict(qwen_runtime.spec)
            run_inference(
                runtime,
                dataset_path=src,
                image_dir=img_dir,
                output_path=baseline_output,
                mode="baseline",
            )
            run_inference(
                runtime,
                dataset_path=src,
                image_dir=img_dir,
                output_path=vcd_output,
                mode="vcd",
                baseline_path=baseline_output,
                alpha=0.5,
                noise_step=500,
                seed=7,
            )
            records = read_jsonl(vcd_output, validator=validate_contract_d_record)
            self.assertEqual(len(records), 5)
            for record in records:
                self.assertEqual(record["model_id"], qwen_runtime.spec["repo_id"])
                self.assertEqual(record["model_revision"], qwen_runtime.spec["revision"])
                self.assertEqual(record["vcd_config"]["alpha"], 0.5)
                self.assertEqual(record["vcd_config"]["noise_step"], 500)
                self.assertEqual(record["vcd_config"]["seed"], 7)
            for call in runtime.vcd_calls:
                self.assertEqual(call["alpha"], 0.5)
                self.assertEqual(call["noise_step"], 500)
                self.assertEqual(call["seed"], 7)


@unittest.skipUnless(Image is not None, "PIL is not installed")
class RunnerAuditTests(unittest.TestCase):
    def _write_outputs(self, root):
        src, img_dir = write_fixture_dataset(root)
        baseline_path = root / "baseline.jsonl"
        perturb_path = root / "perturb.jsonl"
        vcd_path = root / "vcd.jsonl"
        run_inference(
            FakeRuntime(),
            dataset_path=src,
            image_dir=img_dir,
            output_path=baseline_path,
            mode="baseline",
        )
        run_inference(
            FakeRuntime(),
            dataset_path=src,
            image_dir=img_dir,
            output_path=perturb_path,
            mode="perturb",
        )
        run_inference(
            FakeRuntime(),
            dataset_path=src,
            image_dir=img_dir,
            output_path=vcd_path,
            mode="vcd",
            baseline_path=baseline_path,
        )
        return baseline_path, perturb_path, vcd_path

    def test_audit_accepts_consistent_outputs_and_cli_reports_summary(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            baseline, perturb, vcd = self._write_outputs(root)
            summary = audit_outputs(
                baseline,
                perturb,
                vcd,
                expected_baseline=5,
                expected_perturb=4,
                expected_vcd=5,
            )
            self.assertEqual(summary["status"], "passed")
            self.assertEqual(summary["counts"], {"baseline": 5, "perturb": 4, "vcd": 5})
            self.assertEqual(summary["duplicates"], {"baseline": 0, "perturb": 0, "vcd": 0})
            self.assertEqual(summary["visual_input_counts"], {"0": 1, "1": 2, "2": 2})
            self.assertEqual(summary["v0_copy_parity"]["checked"], 1)
            self.assertEqual(summary["v0_copy_parity"]["mismatches"], 0)
            self.assertEqual(
                summary["vcd_applied_counts"],
                {"v0_false": 1, "v1_true": 2, "v2_true": 2},
            )
            self.assertEqual(
                summary["vcd_config"],
                {"schedule": "sigmoid", "alpha": 1.0, "beta": 0.1, "noise_step": 500, "seed": 42},
            )
            self.assertEqual(summary["forbidden_gt_keys"], 0)
            code = runner_main(
                [
                    "audit",
                    "--baseline",
                    str(baseline),
                    "--perturb",
                    str(perturb),
                    "--vcd",
                    str(vcd),
                    "--expected-baseline",
                    "5",
                    "--expected-perturb",
                    "4",
                    "--expected-vcd",
                    "5",
                ]
            )
            self.assertEqual(code, 0)

    def test_audit_rejects_missing_and_duplicate_samples(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            baseline, perturb, vcd = self._write_outputs(root)
            baseline_records = read_jsonl(baseline, validator=validate_contract_a_record)
            missing_baseline = root / "baseline_missing.jsonl"
            write_jsonl(
                missing_baseline,
                baseline_records[:-1],
                validator=validate_contract_a_record,
            )
            with self.assertRaisesRegex(ValueError, "record count"):
                audit_outputs(
                    missing_baseline,
                    perturb,
                    vcd,
                    expected_baseline=5,
                    expected_perturb=4,
                    expected_vcd=5,
                )
            vcd_records = read_jsonl(vcd, validator=validate_contract_d_record)
            missing_vcd = root / "vcd_missing.jsonl"
            write_jsonl(
                missing_vcd,
                vcd_records[:-1],
                validator=validate_contract_d_record,
            )
            with self.assertRaisesRegex(ValueError, "sample_id set"):
                audit_outputs(
                    baseline,
                    perturb,
                    missing_vcd,
                    expected_baseline=5,
                    expected_perturb=4,
                    expected_vcd=4,
                )
            duplicate_baseline = root / "baseline_duplicate.jsonl"
            duplicate_rows = baseline_records[:-1] + [copy.deepcopy(baseline_records[0])]
            write_jsonl(
                duplicate_baseline,
                duplicate_rows,
                validator=validate_contract_a_record,
            )
            with self.assertRaisesRegex(ValueError, "Duplicate sample_id"):
                audit_outputs(
                    duplicate_baseline,
                    perturb,
                    vcd,
                    expected_baseline=5,
                    expected_perturb=4,
                    expected_vcd=5,
                )

    def test_audit_rejects_revision_mismatch_and_run_id_mismatch(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            baseline, perturb, vcd = self._write_outputs(root)
            original_vcd = read_jsonl(vcd, validator=validate_contract_d_record)
            for field, value in (
                ("model_id", "other/model"),
                ("model_revision", "0" * 40),
                ("dataset_revision", "sha256:deadbeef"),
            ):
                with self.subTest(field=field):
                    tampered = copy.deepcopy(original_vcd)
                    for record in tampered:
                        record[field] = value
                    target = root / f"vcd_{field}.jsonl"
                    write_jsonl(target, tampered, validator=validate_contract_d_record)
                    with self.assertRaisesRegex(ValueError, field):
                        audit_outputs(
                            baseline,
                            perturb,
                            target,
                            expected_baseline=5,
                            expected_perturb=4,
                            expected_vcd=5,
                        )
            perturb_records = read_jsonl(perturb, validator=validate_contract_b_record)
            for record in perturb_records:
                record["run_id"] = "hb-other"
            tampered_perturb = root / "perturb_run_id.jsonl"
            write_jsonl(
                tampered_perturb,
                perturb_records,
                validator=validate_contract_b_record,
            )
            with self.assertRaisesRegex(ValueError, "run_id mismatch"):
                audit_outputs(
                    baseline,
                    tampered_perturb,
                    vcd,
                    expected_baseline=5,
                    expected_perturb=4,
                    expected_vcd=5,
                )

    def test_audit_rejects_v0_copy_and_applied_mismatches(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            baseline, perturb, vcd = self._write_outputs(root)
            original_vcd = read_jsonl(vcd, validator=validate_contract_d_record)
            v0_index = next(
                index for index, record in enumerate(original_vcd) if record["visual_input"] == 0
            )
            visual_index = next(
                index for index, record in enumerate(original_vcd) if record["visual_input"] != 0
            )
            cases = (
                ("v0_raw_response", v0_index, lambda record: record.__setitem__("raw_response", "No")),
                (
                    "v0_applied_true",
                    v0_index,
                    lambda record: record["vcd_config"].__setitem__("applied", True),
                ),
                (
                    "visual_applied_false",
                    visual_index,
                    lambda record: record["vcd_config"].__setitem__("applied", False),
                ),
            )
            for label, index, mutate in cases:
                with self.subTest(case=label):
                    tampered = copy.deepcopy(original_vcd)
                    mutate(tampered[index])
                    target = root / f"vcd_{label}.jsonl"
                    write_jsonl(target, tampered)
                    with self.assertRaisesRegex(ValueError, "applied|copy|parity"):
                        audit_outputs(
                            baseline,
                            perturb,
                            target,
                            expected_baseline=5,
                            expected_perturb=4,
                            expected_vcd=5,
                        )

    def test_audit_rejects_inconsistent_vcd_hyperparameters_and_gt_leak(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            baseline, perturb, vcd = self._write_outputs(root)
            original_vcd = read_jsonl(vcd, validator=validate_contract_d_record)
            tampered = copy.deepcopy(original_vcd)
            tampered[-1]["vcd_config"]["alpha"] = 2.0
            target = root / "vcd_alpha.jsonl"
            write_jsonl(target, tampered, validator=validate_contract_d_record)
            with self.assertRaisesRegex(ValueError, "vcd_config"):
                audit_outputs(
                    baseline,
                    perturb,
                    target,
                    expected_baseline=5,
                    expected_perturb=4,
                    expected_vcd=5,
                )
            leaked = root / "baseline_leak.jsonl"
            raw_rows = read_jsonl(baseline)
            raw_rows[0]["gt_answer"] = "1"
            leaked.write_text(
                "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in raw_rows),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(HallusionSchemaError, "Forbidden ground-truth key"):
                audit_outputs(
                    leaked,
                    perturb,
                    vcd,
                    expected_baseline=5,
                    expected_perturb=4,
                    expected_vcd=5,
                )


@unittest.skipUnless(Image is not None, "PIL is not installed")
class RunnerSafetyTests(unittest.TestCase):
    def test_run_inference_rejects_output_equal_to_baseline_and_dataset(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, img_dir = write_fixture_dataset(root)
            baseline_output = root / "baseline.jsonl"
            run_inference(FakeRuntime(), dataset_path=src, image_dir=img_dir, output_path=baseline_output, mode="baseline")
            with self.assertRaises(ValueError):
                run_inference(
                    FakeRuntime(),
                    dataset_path=src,
                    image_dir=img_dir,
                    output_path=baseline_output,
                    mode="vcd",
                    baseline_path=baseline_output,
                )
            with self.assertRaises(ValueError):
                run_inference(FakeRuntime(), dataset_path=src, image_dir=img_dir, output_path=src, mode="baseline")

    def test_vcd_rejects_baseline_with_mismatched_model_or_revision(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, img_dir = write_fixture_dataset(root)
            baseline_output = root / "baseline.jsonl"
            run_inference(FakeRuntime(), dataset_path=src, image_dir=img_dir, output_path=baseline_output, mode="baseline")
            original = read_jsonl(baseline_output, validator=validate_contract_a_record)
            for field, value in (
                ("model_id", "other/model"),
                ("model_revision", "0" * 40),
                ("dataset_revision", "sha256:deadbeef"),
            ):
                tampered = copy.deepcopy(original)
                for record in tampered:
                    record[field] = value
                write_jsonl(baseline_output, tampered, validator=validate_contract_a_record)
                with self.assertRaises(ValueError):
                    run_inference(
                        FakeRuntime(),
                        dataset_path=src,
                        image_dir=img_dir,
                        output_path=root / "vcd.jsonl",
                        mode="vcd",
                        baseline_path=baseline_output,
                    )

    def test_resume_rejects_mismatched_metadata_and_vcd_hyperparameters(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, img_dir = write_fixture_dataset(root)
            baseline_output = root / "baseline.jsonl"
            run_inference(FakeRuntime(), dataset_path=src, image_dir=img_dir, output_path=baseline_output, mode="baseline")
            original = read_jsonl(baseline_output, validator=validate_contract_a_record)
            tampered = copy.deepcopy(original)
            for record in tampered:
                record["run_id"] = "hb-other-run"
            write_jsonl(baseline_output, tampered, validator=validate_contract_a_record)
            with self.assertRaises(ValueError):
                run_inference(
                    FakeRuntime(),
                    dataset_path=src,
                    image_dir=img_dir,
                    output_path=baseline_output,
                    mode="baseline",
                    resume=True,
                )
            tampered = copy.deepcopy(original)
            for record in tampered:
                record["model_revision"] = "1" * 40
            write_jsonl(baseline_output, tampered, validator=validate_contract_a_record)
            with self.assertRaises(ValueError):
                run_inference(
                    FakeRuntime(),
                    dataset_path=src,
                    image_dir=img_dir,
                    output_path=baseline_output,
                    mode="baseline",
                    resume=True,
                )
            write_jsonl(baseline_output, original, validator=validate_contract_a_record)
            vcd_output = root / "vcd.jsonl"
            run_inference(
                FakeRuntime(),
                dataset_path=src,
                image_dir=img_dir,
                output_path=vcd_output,
                mode="vcd",
                baseline_path=baseline_output,
            )
            with self.assertRaises(ValueError):
                run_inference(
                    FakeRuntime(),
                    dataset_path=src,
                    image_dir=img_dir,
                    output_path=vcd_output,
                    mode="vcd",
                    baseline_path=baseline_output,
                    resume=True,
                    alpha=0.5,
                )
            with self.assertRaises(ValueError):
                run_inference(
                    FakeRuntime(),
                    dataset_path=src,
                    image_dir=img_dir,
                    output_path=vcd_output,
                    mode="vcd",
                    baseline_path=baseline_output,
                    resume=True,
                    seed=7,
                )


@unittest.skipUnless(Image is not None, "PIL is not installed")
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

    def test_merge_rejects_mixed_engine_records_and_keeps_engine_homogeneous(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, img_dir = write_fixture_dataset(root)
            baseline_output = root / "baseline.jsonl"
            run_inference(FakeRuntime(), dataset_path=src, image_dir=img_dir, output_path=baseline_output, mode="baseline")
            fast_one = root / "fast_one.jsonl"
            fast_two = root / "fast_two.jsonl"
            sym = root / "sym.jsonl"
            run_inference(
                FakeRuntime(),
                dataset_path=src,
                image_dir=img_dir,
                output_path=fast_one,
                mode="vcd_fast",
                baseline_path=baseline_output,
                limit=2,
            )
            run_inference(
                FakeRuntime(),
                dataset_path=src,
                image_dir=img_dir,
                output_path=fast_two,
                mode="vcd_fast",
                baseline_path=baseline_output,
                offset=2,
            )
            run_inference(
                FakeRuntime(),
                dataset_path=src,
                image_dir=img_dir,
                output_path=sym,
                mode="sym_pilot",
                baseline_path=baseline_output,
                offset=2,
                limit=2,
            )
            merged = root / "merged.jsonl"
            summary = merge_jsonl([fast_one, fast_two], merged)
            self.assertEqual(summary["total"], 5)
            merged_records = read_jsonl(merged, validator=validate_contract_d_record)
            self.assertEqual({record["engine"] for record in merged_records}, {"vcd_fast"})
            with self.assertRaisesRegex(ValueError, "engine"):
                merge_jsonl([fast_one, sym], root / "mixed.jsonl")
            tampered = copy.deepcopy(read_jsonl(fast_one, validator=validate_contract_d_record))
            for record in tampered:
                record.pop("engine", None)
            tampered_path = root / "fast_missing_engine.jsonl"
            write_jsonl(tampered_path, tampered, validator=validate_contract_d_record)
            with self.assertRaisesRegex(ValueError, "engine"):
                merge_jsonl([tampered_path, fast_two], root / "mixed_engine.jsonl")

    def test_merge_rejects_output_equal_to_input(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, img_dir = write_fixture_dataset(root)
            shard = root / "shard.jsonl"
            run_inference(FakeRuntime(), dataset_path=src, image_dir=img_dir, output_path=shard, mode="baseline")
            with self.assertRaises(ValueError):
                merge_jsonl([shard], shard)

    def test_merge_rejects_mismatched_vcd_hyperparameters(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, img_dir = write_fixture_dataset(root)
            baseline_output = root / "baseline.jsonl"
            shard_one = root / "vcd_one.jsonl"
            shard_two = root / "vcd_two.jsonl"
            merged = root / "merged.jsonl"
            run_inference(FakeRuntime(), dataset_path=src, image_dir=img_dir, output_path=baseline_output, mode="baseline")
            run_inference(
                FakeRuntime(),
                dataset_path=src,
                image_dir=img_dir,
                output_path=shard_one,
                mode="vcd",
                baseline_path=baseline_output,
                alpha=1.0,
                limit=2,
            )
            run_inference(
                FakeRuntime(),
                dataset_path=src,
                image_dir=img_dir,
                output_path=shard_two,
                mode="vcd",
                baseline_path=baseline_output,
                alpha=0.5,
                offset=2,
            )
            with self.assertRaises(ValueError):
                merge_jsonl([shard_one, shard_two], merged)
            shard_two_records = read_jsonl(shard_two, validator=validate_contract_d_record)
            for field, value in (
                ("alpha", 0.5),
                ("beta", 0.2),
                ("noise_step", 400),
                ("seed", 9),
            ):
                tampered = copy.deepcopy(shard_two_records)
                for record in tampered:
                    record["vcd_config"][field] = value
                tampered_path = root / f"tampered_{field}.jsonl"
                write_jsonl(tampered_path, tampered, validator=validate_contract_d_record)
                with self.assertRaises(ValueError):
                    merge_jsonl([shard_one, tampered_path], merged)


@unittest.skipUnless(Image is not None, "PIL is not installed")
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

    def test_notebook_uses_mode_glob_dynamic_baseline_and_validates_model(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for mode in ("baseline", "vcd"):
                target = root / f"{mode}.ipynb"
                write_kaggle_notebook(target, model_slug="smolvlm2-2.2b-instruct", mode=mode, offset=0, limit=300)
                payload = json.loads(target.read_text(encoding="utf-8"))
                sources = ["".join(cell["source"]) for cell in payload["cells"]]
                setup, run_cell, merge_cell = sources[1], sources[2], sources[3]
                self.assertIn("{MODE}_shard_*.jsonl", merge_cell)
                self.assertIn("BASELINE_ARG", setup)
                self.assertIn('if MODE == "vcd"', setup)
                self.assertIn("{BASELINE_ARG}", run_cell)
                self.assertNotIn("--baseline {BASE}", run_cell)
            with self.assertRaises(HallusionSchemaError):
                write_kaggle_notebook(root / "bad.ipynb", model_slug="missing-model-slug")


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

    def test_runtime_c5_configures_portable_and_float16_fallback_adapters(self):
        smol_cases = (
            ("kaggle", "cuda:0", None, True),
            ("local", "cuda:0", "float16", True),
            ("local", "cpu", None, True),
            ("local", "cuda:0", None, False),
        )
        for env, device, dtype, expected_portable in smol_cases:
            with self.subTest(env=env, device=device, dtype=dtype):
                runtime = HallusionModelRuntime(
                    "smolvlm2-2.2b-instruct",
                    env=env,
                    device=device,
                    dtype=dtype,
                )
                adapter = runtime._create_adapter()
                self.assertIsInstance(adapter, SmolVLM2Adapter)
                self.assertEqual(adapter.config.portable, expected_portable)
        qwen_runtime = HallusionModelRuntime("qwen3-vl-4b-instruct", env="kaggle", device="cuda:0")
        qwen_adapter = qwen_runtime._create_adapter()
        self.assertIsInstance(qwen_adapter, MMHalModelAdapter)
        self.assertTrue(qwen_adapter.allow_float16_fallback)
        phi_runtime = HallusionModelRuntime("phi4-multimodal-instruct", env="kaggle", device="cuda:0")
        phi_adapter = phi_runtime._create_adapter()
        self.assertIsInstance(phi_adapter, MMHalModelAdapter)
        self.assertTrue(phi_adapter.allow_float16_fallback)
        direct = MMHalModelAdapter(MMHAL_MODELS["qwen3-vl-4b-instruct"], device="cuda:0")
        self.assertFalse(direct.allow_float16_fallback)

    def test_generation_result_exposes_optional_yes_no_probs(self):
        result = GenerationResult(sample_id="s1", raw_response="Yes", elapsed_ms=1.0)
        self.assertIsNone(result.yes_no_probs)
        with_probs = GenerationResult(sample_id="s1", raw_response="Yes", elapsed_ms=1.0, yes_no_probs={"p_yes": 0.9})
        self.assertEqual(with_probs.yes_no_probs, {"p_yes": 0.9})


class StubTokenizer:
    def __init__(self):
        self.vocab = {
            "Yes": 11,
            "yes": 12,
            " Yes": 15,
            " yes": 16,
            "YES": 17,
            "No": 14,
            "no": 18,
            " No": 19,
            " no": 20,
            "NO": 21,
        }
        self.unk_token_id = 0

    def encode(self, text, add_special_tokens=False):
        if text in self.vocab:
            return [self.vocab[text]]
        return [self.unk_token_id]

    def decode(self, tokens, skip_special_tokens=True):
        return "Yes"


class CallableStubTokenizer(StubTokenizer):
    def __init__(self):
        super().__init__()
        self.call_args = []

    def __call__(self, *args, **kwargs):
        self.call_args.append((args, kwargs))
        return RejectingBatch(
            {
                "input_ids": torch.tensor([[5, 6, 7]], dtype=torch.long),
                "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
            }
        )


class RejectingBatch(dict):
    def __init__(self, data):
        super().__init__(data)
        self.to_calls = []

    def to(self, *args, **kwargs):
        self.to_calls.append((args, kwargs))
        raise TypeError("BatchEncoding.to only accepts a device")


class StubAutoProcessor:
    def __init__(self, image_key="pixel_values", fail_text=False):
        self.image_key = image_key
        self.fail_text = fail_text
        self.tokenizer = StubTokenizer()
        self.calls = []

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
        parts = []
        for item in messages[0]["content"]:
            if item.get("type") == "text":
                parts.append(item["text"])
        return "\n".join(parts)

    def __call__(self, text=None, images=None, return_tensors="pt", **kwargs):
        self.calls.append({"text": text, "images": images, "return_tensors": return_tensors})
        if images is None and self.fail_text:
            raise TypeError("text-only processor unsupported")
        data = {
            "input_ids": torch.tensor([[5, 6, 7]], dtype=torch.long),
            "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
        }
        if images is not None:
            data[self.image_key] = torch.full((1, 2, 2, 2), 0.5, dtype=torch.float32)
        return RejectingBatch(data)

    def decode(self, tokens, skip_special_tokens=True):
        return "Yes"


class StubGenerationConfig:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.eos_token_id = kwargs.get("eos_token_id")


class StubGenerateModel:
    def __init__(self):
        self.device = torch.device("cpu")
        self.generation_config = types.SimpleNamespace(bos_token_id=1, eos_token_id=2, pad_token_id=0)
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        input_ids = kwargs["input_ids"]
        input_len = input_ids.shape[-1]
        prompt = torch.full((1, input_len), 5, dtype=torch.long)
        tokens = torch.tensor([[11, 2]], dtype=torch.long)
        sequence = torch.cat([prompt, tokens], dim=1)
        if kwargs.get("return_dict_in_generate"):
            scores = torch.full((1, 30), -1.0, dtype=torch.float32)
            scores[0, 11] = 4.0
            scores[0, 14] = 1.0
            return types.SimpleNamespace(sequences=sequence, scores=(scores,))
        return sequence


class StubScoreModel:
    def __init__(self):
        self.device = torch.device("cpu")
        self.generation_config = types.SimpleNamespace(eos_token_id=2)
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        seq_len = kwargs["input_ids"].shape[-1]
        logits = torch.zeros(1, seq_len, 30, dtype=torch.float32)
        logits[0, -1, 11] = 4.0
        logits[0, -1, 15] = 3.5
        logits[0, -1, 14] = 1.0
        return types.SimpleNamespace(logits=logits)


class StubCache:
    def __init__(self, index):
        self.index = index


class StubVcdModel:
    def __init__(self, image_key):
        self.device = torch.device("cpu")
        self.generation_config = types.SimpleNamespace(eos_token_id=2)
        self.image_key = image_key
        self.prepare_calls = []
        self.forward_calls = []
        self._calls = 0

    def prepare_inputs_for_generation(
        self,
        input_ids,
        next_sequence_length=None,
        past_key_values=None,
        attention_mask=None,
        position_ids=None,
        is_first_iteration=False,
        **kwargs,
    ):
        self.prepare_calls.append(
            {
                "input_ids_shape": tuple(input_ids.shape),
                "next_sequence_length": next_sequence_length,
                "past_key_values": past_key_values,
                "attention_mask_shape": tuple(attention_mask.shape) if attention_mask is not None else None,
                "position_ids_shape": tuple(position_ids.shape) if position_ids is not None else None,
                "position_ids_last": position_ids[..., -1].tolist() if position_ids is not None else None,
                "is_first_iteration": is_first_iteration,
                "has_image_key": kwargs.get(self.image_key) is not None,
                "image_kwargs": [
                    key
                    for key in kwargs
                    if key in ("pixel_values", "input_image_embeds", "image_pixel_values", "image_sizes")
                ],
                "use_cache": kwargs.get("use_cache"),
            }
        )
        if next_sequence_length is not None:
            input_ids = input_ids[:, -next_sequence_length:]
        prepared = {
            "input_ids": input_ids,
            "use_cache": kwargs.get("use_cache", True),
            "past_key_values": past_key_values,
        }
        if attention_mask is not None:
            prepared["attention_mask"] = attention_mask
        if position_ids is not None:
            if position_ids.shape[-1] != input_ids.shape[-1]:
                position_ids = position_ids[..., -input_ids.shape[-1]:]
            prepared["position_ids"] = position_ids
        for key, value in kwargs.items():
            if key == "use_cache":
                continue
            if (
                not is_first_iteration
                and kwargs.get("use_cache", True)
                and key in ("pixel_values", "input_image_embeds", "image_pixel_values", "image_sizes", "image_grid_thw")
            ):
                continue
            prepared[key] = value
        return prepared

    def __call__(self, **kwargs):
        call_index = self._calls
        self._calls += 1
        step = call_index // 2
        branch = "orig" if call_index % 2 == 0 else "noisy"
        seq_len = kwargs["input_ids"].shape[-1]
        logits = torch.zeros(1, seq_len, 30, dtype=torch.float32)
        if step == 0:
            if branch == "orig":
                logits[:, -1, 11] = 4.0
                logits[:, -1, 12] = 4.0
                logits[:, -1, 14] = 3.0
            else:
                logits[:, -1, 14] = 1.0
        else:
            logits[:, -1, 2] = 5.0
            logits[:, -1, 11] = 1.0
        cache = StubCache(call_index)
        self.forward_calls.append(
            {
                "keys": sorted(kwargs.keys()),
                "input_ids_shape": tuple(kwargs["input_ids"].shape),
                "attention_mask_shape": tuple(kwargs["attention_mask"].shape)
                if kwargs.get("attention_mask") is not None
                else None,
                "position_ids_last": kwargs["position_ids"][..., -1].tolist()
                if kwargs.get("position_ids") is not None
                else None,
                "past_key_values": kwargs.get("past_key_values"),
                "has_image_key": kwargs.get(self.image_key) is not None,
                "returned_past": cache,
            }
        )
        return types.SimpleNamespace(logits=logits, past_key_values=cache)


class StubPhi4VcdModel(StubVcdModel):
    """Mimics Phi-4 remote prepare_inputs_for_generation forwarding num_logits_to_keep=None."""

    def __init__(self, image_key):
        super().__init__(image_key)
        self.logit_keep = []

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        input_image_embeds=None,
        image_sizes=None,
        image_attention_mask=None,
        cache_position=None,
        position_ids=None,
        use_cache=True,
        num_logits_to_keep=None,
        **kwargs,
    ):
        prepared = {
            "input_ids": input_ids.clone(),
            "use_cache": use_cache,
            "input_image_embeds": input_image_embeds,
            "image_sizes": image_sizes,
            "image_attention_mask": image_attention_mask,
            "num_logits_to_keep": num_logits_to_keep,
        }
        if past_key_values is not None:
            prepared["past_key_values"] = past_key_values
        if attention_mask is not None:
            prepared["attention_mask"] = attention_mask
        if position_ids is not None:
            prepared["position_ids"] = position_ids
        if cache_position is not None:
            prepared["cache_position"] = cache_position
        return prepared

    def __call__(self, **kwargs):
        self.logit_keep.append(kwargs.get("num_logits_to_keep"))
        if kwargs.get("num_logits_to_keep") is None:
            raise TypeError("bad operand type for unary -: 'NoneType'")
        return super().__call__(**kwargs)


class StubMMHalProcessor:
    def __init__(self, fail_text=True):
        self.fail_text = fail_text
        self.tokenizer = CallableStubTokenizer()
        self.calls = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "prompt"

    def __call__(self, text=None, images=None, padding=True, return_tensors="pt", **kwargs):
        self.calls.append({"text": text, "images": images})
        if images is None and self.fail_text:
            raise TypeError("processor text-only unsupported")
        data = {
            "input_ids": torch.tensor([[5, 6, 7]], dtype=torch.long),
            "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
        }
        if images is not None:
            data["pixel_values"] = torch.full((1, 2, 2, 2), 0.5, dtype=torch.float32)
        return RejectingBatch(data)

    def batch_decode(self, tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False):
        return ["Yes"]


@unittest.skipUnless(torch is not None and Image is not None, "torch and PIL are required")
class StubAdapterRuntimeTests(unittest.TestCase):
    def _make_runtime(self, processor, model):
        runtime = HallusionModelRuntime("smolvlm2-2.2b-instruct", env="local", device="cpu")
        runtime._adapter = types.SimpleNamespace(
            _processor=processor,
            _model=model,
            _dtype=torch.float32,
        )
        runtime._torch = torch
        return runtime

    def _write_image(self, root):
        path = Path(root) / "in.png"
        Image.new("RGB", (6, 4), (10, 20, 30)).save(path)
        return path

    def test_auto_hf_generate_uses_generation_result_and_opt_in_scores(self):
        for image_key in ("pixel_values", "input_image_embeds"):
            with self.subTest(image_key=image_key), tempfile.TemporaryDirectory() as folder:
                image_path = self._write_image(folder)
                processor = StubAutoProcessor(image_key=image_key)
                model = StubGenerateModel()
                adapter = _AutoHFAdapter(
                    {"repo_id": "fake/repo"},
                    device="cpu",
                    cache_dir=None,
                    local_files_only=True,
                    dtype_name="float32",
                )
                adapter._torch = torch
                adapter._dtype = torch.float32
                adapter._generation_config = StubGenerationConfig
                adapter._processor = processor
                adapter._model = model
                plain = adapter.generate(
                    GenerationRequest(
                        sample_id="s1",
                        question="Is it yes?",
                        image_path=image_path,
                        max_new_tokens=2,
                    )
                )
                self.assertEqual(plain.sample_id, "s1")
                self.assertEqual(plain.raw_response, "Yes")
                self.assertIsNone(plain.yes_no_probs)
                self.assertNotIn("return_dict_in_generate", model.calls[-1])
                self.assertNotIn("output_scores", model.calls[-1])
                self.assertIn(image_key, model.calls[-1])
                scored = adapter.generate(
                    GenerationRequest(
                        sample_id="s2",
                        question="Is it yes?",
                        image_path=image_path,
                        max_new_tokens=2,
                        output_scores=True,
                    )
                )
                self.assertEqual(scored.raw_response, "Yes")
                self.assertIsNotNone(scored.yes_no_probs)
                self.assertGreater(scored.yes_no_probs["p_yes"], 0.5)
                self.assertTrue(model.calls[-1]["return_dict_in_generate"])
                self.assertTrue(model.calls[-1]["output_scores"])

    def test_score_yesno_runs_stub_model_with_image_keys(self):
        for image_key in ("pixel_values", "input_image_embeds"):
            with self.subTest(image_key=image_key), tempfile.TemporaryDirectory() as folder:
                image_path = self._write_image(folder)
                model = StubScoreModel()
                processor = StubAutoProcessor(image_key=image_key)
                runtime = self._make_runtime(processor, model)
                probs = runtime.score_yesno("Is it yes?", image_path)
                self.assertGreater(probs["p_yes"], 0.5)
                self.assertIn(image_key, model.calls[-1])
                self.assertEqual(model.calls[-1]["use_cache"], False)
                self.assertEqual(tuple(model.calls[-1]["attention_mask"].shape), (1, 3))

    def test_greedy_vcd_prepares_each_branch_and_drops_images_after_first_step(self):
        for image_key in ("pixel_values", "input_image_embeds", "image_pixel_values"):
            with self.subTest(image_key=image_key), tempfile.TemporaryDirectory() as folder:
                image_path = self._write_image(folder)
                model = StubVcdModel(image_key)
                processor = StubAutoProcessor(image_key=image_key)
                runtime = self._make_runtime(processor, model)
                result = runtime.vcd_generate(
                    "Is it yes?",
                    image_path,
                    max_new_tokens=2,
                    sample_id="s1",
                )
                self.assertEqual(result["raw_response"], "Yes")
                self.assertEqual(result["finish_reason"], "stop")
                self.assertEqual(result["generated_tokens"], 2)
                self.assertIsNotNone(result["yes_no_probs"])
                self.assertEqual(len(model.prepare_calls), 4)
                self.assertEqual(len(model.forward_calls), 4)
                first = model.prepare_calls[0]
                self.assertIsNone(first["next_sequence_length"])
                self.assertTrue(first["is_first_iteration"])
                self.assertTrue(first["has_image_key"])
                self.assertEqual(first["input_ids_shape"], (1, 3))
                self.assertEqual(first["attention_mask_shape"], (1, 3))
                self.assertEqual(first["position_ids_shape"], (1, 3))
                self.assertEqual(first["position_ids_last"], [2])
                second = model.prepare_calls[2]
                self.assertEqual(second["next_sequence_length"], 1)
                self.assertFalse(second["is_first_iteration"])
                self.assertFalse(second["has_image_key"])
                self.assertEqual(second["image_kwargs"], [])
                self.assertEqual(second["input_ids_shape"], (1, 4))
                self.assertEqual(second["attention_mask_shape"], (1, 4))
                self.assertEqual(second["position_ids_shape"], (1, 4))
                self.assertEqual(second["position_ids_last"], [3])
                self.assertEqual(model.forward_calls[0]["input_ids_shape"], (1, 3))
                self.assertEqual(model.forward_calls[2]["input_ids_shape"], (1, 1))
                self.assertEqual(model.forward_calls[0]["position_ids_last"], [2])
                self.assertEqual(model.forward_calls[2]["position_ids_last"], [3])
                self.assertEqual(model.forward_calls[2]["attention_mask_shape"], (1, 4))
                self.assertTrue(model.forward_calls[0]["has_image_key"])
                self.assertTrue(model.forward_calls[1]["has_image_key"])
                self.assertFalse(model.forward_calls[2]["has_image_key"])
                self.assertFalse(model.forward_calls[3]["has_image_key"])
                self.assertIsNone(model.forward_calls[0]["past_key_values"])
                self.assertIsNone(model.forward_calls[1]["past_key_values"])
                self.assertIs(model.forward_calls[2]["past_key_values"], model.forward_calls[0]["returned_past"])
                self.assertIs(model.forward_calls[3]["past_key_values"], model.forward_calls[1]["returned_past"])
                self.assertIsNot(
                    model.forward_calls[2]["past_key_values"],
                    model.forward_calls[3]["past_key_values"],
                )

    def test_greedy_vcd_supplies_num_logits_to_keep_for_phi4_style_prepare(self):
        with tempfile.TemporaryDirectory() as folder:
            image_path = self._write_image(folder)
            model = StubPhi4VcdModel("input_image_embeds")
            processor = StubAutoProcessor(image_key="input_image_embeds")
            runtime = self._make_runtime(processor, model)
            result = runtime.vcd_generate(
                "Is it yes?",
                image_path,
                max_new_tokens=2,
                sample_id="s1",
            )
            self.assertEqual(result["raw_response"], "Yes")
            self.assertEqual(result["finish_reason"], "stop")
            self.assertEqual(result["generated_tokens"], 2)
            self.assertEqual(len(model.forward_calls), 4)
            self.assertEqual(model.logit_keep, [1, 1, 1, 1])
            self.assertNotIn("logits_to_keep", model.forward_calls[0]["keys"])
            self.assertTrue(model.forward_calls[0]["has_image_key"])
            self.assertTrue(model.forward_calls[1]["has_image_key"])
            self.assertFalse(model.forward_calls[2]["has_image_key"])
            self.assertFalse(model.forward_calls[3]["has_image_key"])
            self.assertIs(model.forward_calls[2]["past_key_values"], model.forward_calls[0]["returned_past"])
            self.assertIs(model.forward_calls[3]["past_key_values"], model.forward_calls[1]["returned_past"])

    def test_vcd_generate_propagates_oom_without_cache_fallback(self):
        errors = [RuntimeError("CUDA out of memory during VCD")]
        oom_type = getattr(torch, "OutOfMemoryError", None)
        if isinstance(oom_type, type):
            errors.append(oom_type("out of memory"))
        cuda_oom_type = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
        if isinstance(cuda_oom_type, type) and cuda_oom_type is not oom_type:
            errors.append(cuda_oom_type("out of memory"))
        named = type("OutOfMemoryError", (RuntimeError,), {})
        errors.append(named("synthetic"))
        for error in errors:
            with self.subTest(error=type(error).__name__ + ":" + str(error)):
                runtime = HallusionModelRuntime("smolvlm2-2.2b-instruct", env="local", device="cpu")
                runtime._adapter = types.SimpleNamespace(_processor=object(), _model=object(), _dtype=torch.float32)
                runtime._torch = torch
                calls = []

                def fake_greedy(*args, **kwargs):
                    calls.append(kwargs.get("use_cache"))
                    raise error

                runtime._greedy_vcd = fake_greedy
                with self.assertRaises(type(error)):
                    runtime.vcd_generate("prompt", Path("dummy.png"), max_new_tokens=1, sample_id="s1")
                self.assertEqual(calls, [True])


@unittest.skipUnless(torch is not None and Image is not None, "torch and PIL are required")
class AdapterTextOnlyAndScoreFlagTests(unittest.TestCase):
    def test_smolvlm2_gating_text_only_fallback_and_opt_in_scores(self):
        config = SmolVLM2Config(device="cuda:0", portable=True)
        adapter = SmolVLM2Adapter(config)
        adapter._torch = torch
        adapter._dtype = torch.float32
        adapter._image = Image
        adapter._generation_config = StubGenerationConfig
        adapter._model = StubGenerateModel()
        processor = StubAutoProcessor(fail_text=True)
        fallback = CallableStubTokenizer()
        processor.tokenizer = fallback
        adapter._processor = processor
        with self.assertRaises(ModelInputError):
            adapter.generate(GenerationRequest(sample_id="s0", question="Is it yes?"))
        result = adapter.generate(
            GenerationRequest(
                sample_id="s1",
                question="Is it yes?",
                max_new_tokens=2,
                allow_text_only=True,
            )
        )
        self.assertEqual(result.raw_response, "Yes")
        self.assertIsNone(result.yes_no_probs)
        self.assertEqual(len(fallback.call_args), 1)
        self.assertNotIn("return_dict_in_generate", adapter._model.calls[-1])
        self.assertNotIn("output_scores", adapter._model.calls[-1])
        scored = adapter.generate(
            GenerationRequest(
                sample_id="s2",
                question="Is it yes?",
                max_new_tokens=2,
                allow_text_only=True,
                output_scores=True,
            )
        )
        self.assertIsNotNone(scored.yes_no_probs)
        self.assertGreater(scored.yes_no_probs["p_yes"], 0.5)
        self.assertTrue(adapter._model.calls[-1]["return_dict_in_generate"])
        self.assertTrue(adapter._model.calls[-1]["output_scores"])
        self.assertIs(adapter._model.calls[-1]["input_ids"].dtype, torch.long)

    def test_mmhal_qwen3_gating_text_only_fallback_and_opt_in_scores(self):
        adapter = MMHalModelAdapter(
            MMHAL_MODELS["qwen3-vl-4b-instruct"],
            device="cpu",
            cache_dir=None,
            local_files_only=True,
        )
        adapter._torch = torch
        adapter._model = StubGenerateModel()
        processor = StubMMHalProcessor(fail_text=True)
        adapter._processor = processor
        with self.assertRaises(ModelInputError):
            adapter.generate(GenerationRequest(sample_id="s0", question="Is it yes?"))
        result = adapter.generate(
            GenerationRequest(
                sample_id="s1",
                question="Is it yes?",
                max_new_tokens=2,
                allow_text_only=True,
            )
        )
        self.assertEqual(result.raw_response, "Yes")
        self.assertIsNone(result.yes_no_probs)
        self.assertEqual(len(processor.tokenizer.call_args), 1)
        self.assertNotIn("return_dict_in_generate", adapter._model.calls[-1])
        self.assertNotIn("output_scores", adapter._model.calls[-1])
        scored = adapter.generate(
            GenerationRequest(
                sample_id="s2",
                question="Is it yes?",
                max_new_tokens=2,
                allow_text_only=True,
                output_scores=True,
            )
        )
        self.assertIsNotNone(scored.yes_no_probs)
        self.assertGreater(scored.yes_no_probs["p_yes"], 0.5)
        self.assertTrue(adapter._model.calls[-1]["return_dict_in_generate"])
        self.assertTrue(adapter._model.calls[-1]["output_scores"])
        with tempfile.TemporaryDirectory() as folder:
            image_path = Path(folder) / "in.png"
            Image.new("RGB", (6, 4), (10, 20, 30)).save(image_path)
            processor.fail_text = False
            imaged = adapter.generate(
                GenerationRequest(
                    sample_id="s3",
                    question="Is it yes?",
                    image_path=image_path,
                    max_new_tokens=2,
                )
            )
            self.assertEqual(imaged.raw_response, "Yes")
            self.assertIsNone(imaged.yes_no_probs)
            self.assertTrue(processor.calls[-1]["images"])


@unittest.skipUnless(torch is not None, "torch is required")
class Qwen3FallbackTests(unittest.TestCase):
    def test_qwen3_requires_bf16_by_default_and_allows_float16_fallback(self):
        loaded = []

        class FakeQwen3:
            @classmethod
            def from_pretrained(cls, repo, **kwargs):
                loaded.append(kwargs)
                model = cls()
                model.repo = repo
                return model

            def eval(self):
                return self

        class FakeAutoModelForCausalLM:
            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                raise AssertionError("Phi4 path should not be used")

        class FakeProcessor:
            @classmethod
            def from_pretrained(cls, repo, **kwargs):
                return types.SimpleNamespace(repo=repo)

        fake_transformers = types.ModuleType("transformers")
        fake_transformers.AutoModelForCausalLM = FakeAutoModelForCausalLM
        fake_transformers.AutoProcessor = FakeProcessor
        fake_transformers.Qwen3VLForConditionalGeneration = FakeQwen3
        with mock.patch.dict(sys.modules, {"transformers": fake_transformers}), mock.patch.object(
            torch.cuda, "is_available", return_value=True
        ), mock.patch.object(
            torch.cuda, "device", return_value=contextlib.nullcontext()
        ), mock.patch.object(
            torch.cuda, "mem_get_info", return_value=(8 * 1024 ** 3, 8 * 1024 ** 3)
        ), mock.patch.object(
            torch.cuda, "is_bf16_supported", return_value=False
        ), mock.patch.object(
            torch.cuda, "empty_cache"
        ):
            strict = MMHalModelAdapter(
                MMHAL_MODELS["qwen3-vl-4b-instruct"],
                device="cuda:0",
                cache_dir=None,
                local_files_only=True,
            )
            with self.assertRaises(ModelAdapterError):
                strict.load()
            self.assertEqual(loaded, [])
            strict.close()
            fallback = MMHalModelAdapter(
                MMHAL_MODELS["qwen3-vl-4b-instruct"],
                device="cuda:0",
                cache_dir=None,
                local_files_only=True,
                allow_float16_fallback=True,
            )
            fallback.load()
            self.assertIsNotNone(fallback._model)
            self.assertEqual(len(loaded), 1)
            self.assertIs(loaded[0]["dtype"], torch.float16)
            self.assertEqual(loaded[0]["device_map"], "auto")
            fallback.close()


class ByteLevelBPETokenizer:
    """Minimal GPT/Qwen byte-level BPE tokenizer stub exposing Ġ-prefixed tokens."""

    def __init__(self):
        self.vocab = {
            "Yes": 23,
            "yes": 24,
            "ĠYes": 25,
            "Ġyes": 26,
            "YES": 27,
            "No": 28,
            "no": 29,
            "ĠNo": 30,
            "Ġno": 31,
            "NO": 32,
        }
        self.unk_token_id = 0
        self.call_args = []

    def encode(self, text, add_special_tokens=False):
        token = text.replace(" ", "Ġ")
        if token in self.vocab:
            return [self.vocab[token]]
        return [self.unk_token_id]

    def decode(self, tokens, skip_special_tokens=True):
        return "Yes"

    def __call__(self, *args, **kwargs):
        self.call_args.append((args, kwargs))
        return RejectingBatch(
            {
                "input_ids": torch.tensor([[5, 6, 7]], dtype=torch.long),
                "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
            }
        )


class StubByteLevelScoreModel:
    def __init__(self, yes_id=25, no_id=30):
        self.device = torch.device("cpu")
        self.generation_config = types.SimpleNamespace(eos_token_id=2)
        self.calls = []
        self.yes_id = yes_id
        self.no_id = no_id

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        seq_len = kwargs["input_ids"].shape[-1]
        logits = torch.zeros(1, seq_len, 40, dtype=torch.float32)
        logits[0, -1, self.yes_id] = 3.0
        logits[0, -1, self.no_id] = 1.0
        return types.SimpleNamespace(logits=logits)


class StubQwen3VcdModel:
    """Mimics Qwen3-VL prepare_inputs_for_generation with position_ids/cache_position."""

    def __init__(self):
        self.device = torch.device("cpu")
        self.generation_config = types.SimpleNamespace(eos_token_id=2)
        self.prepare_calls = []
        self.forward_calls = []
        self._calls = 0

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        position_ids=None,
        cache_position=None,
        use_cache=True,
        pixel_values=None,
        image_grid_thw=None,
        **kwargs,
    ):
        self.prepare_calls.append(
            {
                "input_ids_shape": tuple(input_ids.shape),
                "past_key_values": past_key_values,
                "attention_mask_shape": tuple(attention_mask.shape) if attention_mask is not None else None,
                "position_ids_shape": tuple(position_ids.shape) if position_ids is not None else None,
                "position_ids_last": position_ids[..., -1].tolist() if position_ids is not None else None,
                "cache_position": cache_position.tolist() if cache_position is not None else None,
                "use_cache": use_cache,
                "has_image_key": pixel_values is not None,
                "has_image_grid": image_grid_thw is not None,
            }
        )
        if past_key_values is not None and input_ids.shape[-1] > 1:
            input_ids = input_ids[:, -1:]
        if position_ids is not None and position_ids.shape[-1] != input_ids.shape[-1]:
            position_ids = position_ids[..., -input_ids.shape[-1]:]
        prepared = {
            "input_ids": input_ids,
            "use_cache": use_cache,
            "past_key_values": past_key_values,
        }
        if attention_mask is not None:
            prepared["attention_mask"] = attention_mask
        if position_ids is not None:
            prepared["position_ids"] = position_ids
        if cache_position is not None:
            prepared["cache_position"] = cache_position
        if pixel_values is not None:
            prepared["pixel_values"] = pixel_values
        if image_grid_thw is not None:
            prepared["image_grid_thw"] = image_grid_thw
        for key, value in kwargs.items():
            if value is not None:
                prepared[key] = value
        return prepared

    def __call__(self, **kwargs):
        call_index = self._calls
        self._calls += 1
        step = call_index // 2
        branch = "orig" if call_index % 2 == 0 else "noisy"
        seq_len = kwargs["input_ids"].shape[-1]
        logits = torch.zeros(1, seq_len, 30, dtype=torch.float32)
        if step == 0:
            if branch == "orig":
                logits[:, -1, 11] = 4.0
                logits[:, -1, 12] = 4.0
                logits[:, -1, 14] = 3.0
            else:
                logits[:, -1, 14] = 1.0
        else:
            logits[:, -1, 2] = 5.0
            logits[:, -1, 11] = 1.0
        cache = StubCache(call_index)
        self.forward_calls.append(
            {
                "keys": sorted(kwargs.keys()),
                "input_ids_shape": tuple(kwargs["input_ids"].shape),
                "attention_mask_shape": tuple(kwargs["attention_mask"].shape)
                if kwargs.get("attention_mask") is not None
                else None,
                "position_ids_last": kwargs["position_ids"][..., -1].tolist()
                if kwargs.get("position_ids") is not None
                else None,
                "cache_position": kwargs["cache_position"].tolist()
                if kwargs.get("cache_position") is not None
                else None,
                "past_key_values": kwargs.get("past_key_values"),
                "has_image_key": kwargs.get("pixel_values") is not None,
                "returned_past": cache,
            }
        )
        return types.SimpleNamespace(logits=logits, past_key_values=cache)


@unittest.skipUnless(torch is not None and Image is not None, "torch and PIL are required")
class Qwen3VcdRegressionTests(unittest.TestCase):
    def _make_runtime(self, processor, model):
        runtime = HallusionModelRuntime("qwen3-vl-4b-instruct", env="local", device="cpu")
        runtime._adapter = types.SimpleNamespace(
            _processor=processor,
            _model=model,
            _dtype=torch.float32,
        )
        runtime._torch = torch
        return runtime

    def test_qwen3_v0_text_only_runtime_uses_tokenizer_fallback(self):
        runtime = HallusionModelRuntime("qwen3-vl-4b-instruct", env="local", device="cpu")
        self.assertEqual(runtime.spec["adapter"], "qwen3")
        processor = StubMMHalProcessor(fail_text=True)
        model = StubGenerateModel()
        adapter = MMHalModelAdapter(
            MMHAL_MODELS["qwen3-vl-4b-instruct"],
            device="cpu",
            cache_dir=None,
            local_files_only=True,
        )
        adapter._torch = torch
        adapter._model = model
        adapter._processor = processor
        runtime._adapter = adapter
        runtime._torch = torch
        result = runtime.generate_yesno("Is it yes?")
        self.assertEqual(result["raw_response"], "Yes")
        self.assertIsNotNone(result["yes_no_probs"])
        self.assertGreater(result["yes_no_probs"]["p_yes"], 0.5)
        self.assertEqual(len(processor.tokenizer.call_args), 1)
        self.assertIsNone(processor.calls[0]["images"])
        self.assertIn("input_ids", model.calls[-1])
        self.assertNotIn("pixel_values", model.calls[-1])
        self.assertNotIn("input_image_embeds", model.calls[-1])
        self.assertTrue(model.calls[-1]["return_dict_in_generate"])
        self.assertTrue(model.calls[-1]["output_scores"])

    def test_qwen3_score_yesno_byte_level_bpe_one_step_probs(self):
        tokenizer = ByteLevelBPETokenizer()
        processor = StubMMHalProcessor(fail_text=True)
        processor.tokenizer = tokenizer
        model = StubByteLevelScoreModel(yes_id=25, no_id=30)
        runtime = self._make_runtime(processor, model)
        probs = runtime.score_yesno("Is it yes?")
        self.assertEqual(len(model.calls), 1)
        call = model.calls[0]
        self.assertEqual(call["use_cache"], False)
        self.assertEqual(tuple(call["input_ids"].shape), (1, 3))
        self.assertEqual(tuple(call["attention_mask"].shape), (1, 3))
        self.assertNotIn("pixel_values", call)
        self.assertEqual(len(tokenizer.call_args), 1)
        self.assertEqual(probs["yes_token_ids"], [23, 24, 25, 26, 27])
        self.assertEqual(probs["no_token_ids"], [28, 29, 30, 31, 32])
        self.assertAlmostEqual(probs["p_yes"] + probs["p_no"], 1.0, places=6)
        self.assertAlmostEqual(
            probs["margin"],
            probs["logit_yes"] - probs["logit_no"],
            places=9,
        )
        logits = torch.zeros(40, dtype=torch.float32)
        logits[25] = 3.0
        logits[30] = 1.0
        log_probs = torch.log_softmax(logits, dim=-1)
        expected_margin = float(
            torch.logsumexp(log_probs[[23, 24, 25, 26, 27]], dim=-1)
            - torch.logsumexp(log_probs[[28, 29, 30, 31, 32]], dim=-1)
        )
        self.assertAlmostEqual(probs["margin"], expected_margin, places=6)
        self.assertAlmostEqual(
            probs["p_yes"],
            1.0 / (1.0 + math.exp(-probs["margin"])),
            places=6,
        )

    def test_qwen3_greedy_vcd_tracks_position_cache_and_branch_kv(self):
        with tempfile.TemporaryDirectory() as folder:
            image_path = Path(folder) / "in.png"
            Image.new("RGB", (6, 4), (10, 20, 30)).save(image_path)
            model = StubQwen3VcdModel()
            processor = StubMMHalProcessor(fail_text=False)
            runtime = self._make_runtime(processor, model)
            result = runtime.vcd_generate(
                "Is it yes?",
                image_path,
                max_new_tokens=2,
                sample_id="s1",
            )
            self.assertEqual(result["raw_response"], "Yes")
            self.assertEqual(result["finish_reason"], "stop")
            self.assertEqual(result["generated_tokens"], 2)
            self.assertIsNotNone(result["yes_no_probs"])
            self.assertEqual(len(model.prepare_calls), 4)
            self.assertEqual(len(model.forward_calls), 4)
            first = model.prepare_calls[0]
            self.assertEqual(first["cache_position"], [0, 1, 2])
            self.assertEqual(first["position_ids_last"], [2])
            self.assertIsNone(first["past_key_values"])
            self.assertTrue(first["has_image_key"])
            second = model.prepare_calls[2]
            self.assertEqual(second["cache_position"], [3])
            self.assertEqual(second["position_ids_last"], [3])
            self.assertIs(second["past_key_values"], model.forward_calls[0]["returned_past"])
            noisy_second = model.prepare_calls[3]
            self.assertEqual(noisy_second["cache_position"], [3])
            self.assertEqual(noisy_second["position_ids_last"], [3])
            self.assertIs(
                noisy_second["past_key_values"],
                model.forward_calls[1]["returned_past"],
            )
            self.assertIsNot(
                second["past_key_values"],
                noisy_second["past_key_values"],
            )
            self.assertEqual(model.forward_calls[0]["input_ids_shape"], (1, 3))
            self.assertEqual(model.forward_calls[1]["input_ids_shape"], (1, 3))
            self.assertEqual(model.forward_calls[2]["input_ids_shape"], (1, 1))
            self.assertEqual(model.forward_calls[3]["input_ids_shape"], (1, 1))
            self.assertEqual(model.forward_calls[2]["cache_position"], [3])
            self.assertEqual(model.forward_calls[3]["cache_position"], [3])
            self.assertTrue(model.forward_calls[0]["has_image_key"])
            self.assertTrue(model.forward_calls[1]["has_image_key"])
            self.assertFalse(model.forward_calls[2]["has_image_key"])
            self.assertFalse(model.forward_calls[3]["has_image_key"])
            self.assertIn("position_ids", model.forward_calls[2]["keys"])
            self.assertIn("cache_position", model.forward_calls[2]["keys"])
            self.assertIs(
                model.forward_calls[2]["past_key_values"],
                model.forward_calls[0]["returned_past"],
            )
            self.assertIs(
                model.forward_calls[3]["past_key_values"],
                model.forward_calls[1]["returned_past"],
            )


PA2_FIXTURE_ROWS = [
    {
        "category": "VS",
        "subcategory": "chart",
        "visual_input": "0",
        "set_id": "0",
        "figure_id": "0",
        "question_id": "0",
        "question": "Is the text-only control answer yes?",
        "gt_answer": "1",
        "gt_answer_details": "Control.",
        "filename": None,
    },
    {
        "category": "VS",
        "subcategory": "chart",
        "visual_input": "1",
        "set_id": "0",
        "figure_id": "0",
        "question_id": "1",
        "question": "Does the chart show four?",
        "gt_answer": "1",
        "gt_answer_details": "Chart shows four.",
        "filename": "VS/chart/0_0.png",
    },
    {
        "category": "VS",
        "subcategory": "table",
        "visual_input": "1",
        "set_id": "1",
        "figure_id": "1",
        "question_id": "0",
        "question": "Does the table list China first?",
        "gt_answer": "1",
        "gt_answer_details": "China first.",
        "filename": "VS/table/1_0.png",
    },
    {
        "category": "VD",
        "subcategory": "ocr",
        "visual_input": "2",
        "set_id": "2",
        "figure_id": "2",
        "question_id": "0",
        "question": "Does the poster mention tiny credit?",
        "gt_answer": "0",
        "gt_answer_details": "Tiny credit is present.",
        "filename": "VD/ocr/2_0.png",
    },
    {
        "category": "VD",
        "subcategory": "illusion",
        "visual_input": "1",
        "set_id": "3",
        "figure_id": "3",
        "question_id": "0",
        "question": "Is the illusion line straight?",
        "gt_answer": "1",
        "gt_answer_details": "Line is straight.",
        "filename": "VD/illusion/3_0.png",
    },
]


def write_pa2_fixture_dataset(root):
    src = root / "HallusionBench.json"
    src.write_text(json.dumps(PA2_FIXTURE_ROWS, ensure_ascii=False), encoding="utf-8-sig")
    img_dir = root / "images"
    for row in PA2_FIXTURE_ROWS:
        rel = row.get("filename")
        if not rel:
            continue
        target = img_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        size = (200, 150) if "/ocr/" in rel else (100, 100)
        Image.new("RGB", size, (20, 30, 40)).save(target)
    return src, img_dir


class FakeOcrBackend:
    name = "fake-ocr"
    version = "0.1"

    def __init__(self):
        self.calls = []

    def extract(self, image_path):
        path = Path(image_path)
        self.calls.append(path)
        parts = {part.lower() for part in path.parts}
        if "ocr" in parts:
            return [
                OcrLine("TINY CREDIT", 0.90, [(10, 130), (70, 130), (70, 140), (10, 140)]),
                OcrLine("Body text", 0.80, [(10, 20), (80, 20), (80, 30), (10, 30)]),
                OcrLine("low confidence", 0.20, [(0, 0), (100, 0), (100, 30), (0, 30)]),
            ]
        return [OcrLine("Table heading", 0.70, [(0, 0), (50, 0), (50, 20), (0, 20)])]


@unittest.skipUnless(Image is not None, "PIL is not installed")
class TestPa2PromptAndSelectiveRunner(unittest.TestCase):
    def test_pa2_prompt_tags_filters_sorts_formats_and_caps(self):
        lines = [
            {"text": "HEADER", "conf": 0.95, "bbox": [0, 0, 500, 60]},
            {"text": "BODY", "conf": 0.80, "bbox": [100, 100, 500, 125]},
            {"text": "BODY2", "conf": 0.61, "bbox": [100, 200, 300, 225]},
            {"text": "TINY", "conf": 0.90, "bbox": [0, 450, 100, 455]},
            {"text": "LOW", "conf": 0.54, "bbox": [0, 0, 1000, 500]},
        ]
        prompt, tags, count = build_pa2_ocr_grounded_prompt(
            "Is the header there?", lines, (1000, 500)
        )
        self.assertEqual(count, 4)
        self.assertEqual(tags, ["LARGE_TITLE", "BODY", "BODY", "SMALL_FINEPRINT"])
        self.assertIn("Detected text in the image", prompt)
        self.assertIn(
            '- [LARGE_TITLE] "HEADER" (bbox=[0.0, 0.0, 0.5, 0.12], conf=0.95)', prompt
        )
        self.assertIn(
            '- [SMALL_FINEPRINT] "TINY" (bbox=[0.0, 0.9, 0.1, 0.91], conf=0.90)', prompt
        )
        self.assertNotIn("LOW", prompt)
        self.assertLess(prompt.index("HEADER"), prompt.index("BODY"))
        self.assertLess(prompt.index("BODY2"), prompt.index("TINY"))
        self.assertIn("Question: Is the header there?", prompt)
        self.assertTrue(prompt.endswith("Answer with Yes or No only."))
        self.assertNotIn("gt_answer", prompt.lower())

        ocr_line_prompt, ocr_line_tags, ocr_line_count = build_pa2_ocr_grounded_prompt(
            "Q?",
            [OcrLine("X", 0.9, [(0, 0), (100, 0), (100, 50), (0, 50)])],
            (100, 100),
        )
        self.assertEqual(ocr_line_count, 1)
        self.assertEqual(ocr_line_tags, ["LARGE_TITLE"])
        self.assertIn('bbox=[0.0, 0.0, 1.0, 0.5]', ocr_line_prompt)

        many_lines = [
            {"text": f"line-{idx}", "conf": 0.8, "bbox": [0, idx * 10, 100 + idx, idx * 10 + 5]}
            for idx in range(25)
        ]
        capped_prompt, capped_tags, capped_count = build_pa2_ocr_grounded_prompt(
            "Q?", many_lines, (500, 500), max_lines=20
        )
        self.assertEqual(capped_count, 20)
        self.assertEqual(len(capped_tags), 20)
        self.assertEqual(capped_prompt.count("- ["), 20)

        empty_prompt, empty_tags, empty_count = build_pa2_ocr_grounded_prompt(
            "Q?", [], (100, 100)
        )
        self.assertEqual(empty_count, 0)
        self.assertEqual(empty_tags, [])
        self.assertIn("- (no confident text detected)", empty_prompt)
        self.assertTrue(empty_prompt.endswith("Answer with Yes or No only."))

        below_prompt, below_tags, below_count = build_pa2_ocr_grounded_prompt(
            "Q?",
            [{"text": "LOW", "conf": 0.10, "bbox": [0, 0, 50, 50]}],
            (100, 100),
        )
        self.assertEqual(below_count, 0)
        self.assertEqual(below_tags, [])
        self.assertIn("- (no confident text detected)", below_prompt)

    def test_extract_pa2_ocr_lines_caches_unscaled_pixels_and_reuses_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _, img_dir = write_pa2_fixture_dataset(root)
            image_path = img_dir / "VD/ocr/2_0.png"
            cache_dir = root / "pa2_ocr_cache"
            backend = FakeOcrBackend()
            lines, size = _extract_pa2_ocr_lines(image_path, backend, cache_dir)
            self.assertEqual(size, (200, 150))
            self.assertEqual(len(backend.calls), 1)
            self.assertEqual(lines[0]["bbox"], [10.0, 130.0, 70.0, 140.0])
            digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
            cache_path = cache_dir / f"{digest}.json"
            self.assertTrue(cache_path.is_file())
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["width"], 200)
            self.assertEqual(payload["height"], 150)
            self.assertEqual(payload["lines"][0]["bbox"], [10.0, 130.0, 70.0, 140.0])
            cached_lines, cached_size = _extract_pa2_ocr_lines(image_path, backend, cache_dir)
            self.assertEqual(cached_lines, lines)
            self.assertEqual(cached_size, (200, 150))
            self.assertEqual(len(backend.calls), 1)

    def test_runner_pa2_runs_only_eligible_samples_and_resumes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, img_dir = write_pa2_fixture_dataset(root)
            output = root / "pa2.jsonl"
            runtime = FakeRuntime()
            backend = FakeOcrBackend()
            summary = run_inference(
                runtime,
                dataset_path=src,
                image_dir=img_dir,
                output_path=output,
                mode="pa2",
                ocr_backend=backend,
            )
            self.assertEqual(summary["mode"], "pa2")
            self.assertEqual(summary["total"], 2)
            self.assertEqual(summary["expected_total"], 2)
            self.assertEqual(summary["completed"], 2)
            self.assertEqual(summary["failed"], 0)
            records = read_jsonl(output, validator=validate_pa2_record)
            self.assertEqual(
                [record["sample_id"] for record in records],
                ["hb-VS-table-1-1-0-v1", "hb-VD-ocr-2-2-0-v2"],
            )
            self.assertEqual(collect_keys(records) & FORBIDDEN_INFERENCE_KEYS, set())
            for record in records:
                validate_pa2_record(record, expected_model_id=runtime.spec["repo_id"])
                self.assertEqual(record["mode"], "pa2_ocr_grounded")
                self.assertIn(record["visual_input"], {1, 2})
                self.assertIn(record["subcategory"], {"ocr", "table"})
                self.assertEqual(record["status"], "completed")
                self.assertGreaterEqual(record["ocr_lines_count"], 1)
                self.assertEqual(len(record["ocr_tags"]), record["ocr_lines_count"])
                self.assertIn("Detected text in the image", record["prompt"])
                self.assertIn("Answer with Yes or No only.", record["prompt"])
            self.assertEqual(len(backend.calls), 2)
            self.assertEqual(len(runtime.generate_calls), 2)
            self.assertTrue(all(path is not None for _, path in runtime.generate_calls))
            ocr_record = next(record for record in records if record["subcategory"] == "ocr")
            self.assertIn('"TINY CREDIT" (bbox=[0.05, 0.867, 0.35, 0.933], conf=0.90)', ocr_record["prompt"])
            self.assertNotIn("low confidence", ocr_record["prompt"])
            digest = hashlib.sha256((img_dir / "VD/ocr/2_0.png").read_bytes()).hexdigest()
            cache_payload = json.loads((root / "pa2_ocr_cache" / f"{digest}.json").read_text(encoding="utf-8"))
            self.assertEqual((cache_payload["width"], cache_payload["height"]), (200, 150))

            resumed_runtime = FakeRuntime()
            resumed_backend = FakeOcrBackend()
            resumed = run_inference(
                resumed_runtime,
                dataset_path=src,
                image_dir=img_dir,
                output_path=output,
                mode="pa2",
                resume=True,
                ocr_backend=resumed_backend,
            )
            self.assertEqual(resumed["total"], 2)
            self.assertEqual(resumed["expected_total"], 2)
            self.assertEqual(resumed["skipped"], 2)
            self.assertEqual(resumed["completed"], 0)
            self.assertEqual(len(resumed_runtime.generate_calls), 0)
            self.assertEqual(len(resumed_backend.calls), 0)
            records_after = read_jsonl(output, validator=validate_pa2_record)
            self.assertEqual(len(records_after), 2)
            self.assertEqual(len({record["sample_id"] for record in records_after}), 2)

    def test_runner_pa2_cli_forwards_ocr_cache_dir(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, img_dir = write_pa2_fixture_dataset(root)
            output = root / "pa2_cli.jsonl"
            cache_dir = root / "custom_pa2_cache"
            runtime = FakeRuntime()
            backend = FakeOcrBackend()
            with mock.patch("worker.hallusion.runner.HallusionModelRuntime", return_value=runtime), mock.patch(
                "worker.hallusion.runner.RapidOcrBackend", return_value=backend
            ):
                code = runner_main(
                    [
                        "run",
                        "--model",
                        "smolvlm2-2.2b-instruct",
                        "--mode",
                        "pa2",
                        "--dataset",
                        str(src),
                        "--image-dir",
                        str(img_dir),
                        "--output",
                        str(output),
                        "--ocr-cache-dir",
                        str(cache_dir),
                    ]
                )
            self.assertEqual(code, 0)
            self.assertTrue(runtime.closed)
            self.assertEqual(len(list(cache_dir.glob("*.json"))), 2)
            records = read_jsonl(output, validator=validate_pa2_record)
            self.assertEqual(len(records), 2)

    def test_sample_ids_file_formats_intersect_split_before_offset_and_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, img_dir = write_fixture_dataset(root)
            splits = write_fixture_splits(root)
            json_ids = root / "ids.json"
            json_ids.write_text(
                json.dumps([FIXTURE_DEV_SAMPLE_IDS[0], FIXTURE_TEST_SAMPLE_IDS[0]]),
                encoding="utf-8",
            )
            self.assertEqual(
                _load_sample_ids_file(json_ids),
                {FIXTURE_DEV_SAMPLE_IDS[0], FIXTURE_TEST_SAMPLE_IDS[0]},
            )
            text_ids = root / "ids.txt"
            text_ids.write_text(
                "\n".join([FIXTURE_DEV_SAMPLE_IDS[0], FIXTURE_DEV_SAMPLE_IDS[1]]) + "\n",
                encoding="utf-8",
            )
            self.assertEqual(
                _load_sample_ids_file(text_ids),
                {FIXTURE_DEV_SAMPLE_IDS[0], FIXTURE_DEV_SAMPLE_IDS[1]},
            )
            dev_intersect_output = root / "dev_intersect.jsonl"
            dev_summary = run_inference(
                FakeRuntime(),
                dataset_path=src,
                image_dir=img_dir,
                output_path=dev_intersect_output,
                mode="baseline",
                split="dev",
                splits_path=splits,
                sample_ids_file=json_ids,
            )
            self.assertEqual(dev_summary["total"], 1)
            self.assertEqual(dev_summary["expected_total"], 1)
            dev_records = read_jsonl(dev_intersect_output, validator=validate_contract_a_record)
            self.assertEqual([record["sample_id"] for record in dev_records], [FIXTURE_DEV_SAMPLE_IDS[0]])

            sliced_output = root / "sliced.jsonl"
            sliced_summary = run_inference(
                FakeRuntime(),
                dataset_path=src,
                image_dir=img_dir,
                output_path=sliced_output,
                mode="baseline",
                offset=1,
                limit=1,
                sample_ids_file=text_ids,
            )
            self.assertEqual(sliced_summary["total"], 1)
            self.assertEqual(sliced_summary["expected_total"], 1)
            sliced_records = read_jsonl(sliced_output, validator=validate_contract_a_record)
            self.assertEqual([record["sample_id"] for record in sliced_records], [FIXTURE_DEV_SAMPLE_IDS[1]])

            resume_output = root / "resume.jsonl"
            first = run_inference(
                FakeRuntime(),
                dataset_path=src,
                image_dir=img_dir,
                output_path=resume_output,
                mode="baseline",
                sample_ids_file=text_ids,
            )
            self.assertEqual(first["total"], 2)
            second = run_inference(
                FakeRuntime(),
                dataset_path=src,
                image_dir=img_dir,
                output_path=resume_output,
                mode="baseline",
                sample_ids_file=text_ids,
                resume=True,
            )
            self.assertEqual(second["total"], 2)
            self.assertEqual(second["expected_total"], 2)
            self.assertEqual(second["skipped"], 2)
            self.assertEqual(second["completed"], 0)
            resumed_records = read_jsonl(resume_output, validator=validate_contract_a_record)
            self.assertEqual(len(resumed_records), 2)
            self.assertEqual(len({record["sample_id"] for record in resumed_records}), 2)

    def test_partial_vcd_run_and_audit_with_allow_partial_vcd(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, img_dir = write_fixture_dataset(root)
            baseline_output = root / "baseline.jsonl"
            perturb_output = root / "perturb.jsonl"
            vcd_output = root / "vcd_partial.jsonl"
            run_inference(FakeRuntime(), dataset_path=src, image_dir=img_dir, output_path=baseline_output, mode="baseline")
            run_inference(FakeRuntime(), dataset_path=src, image_dir=img_dir, output_path=perturb_output, mode="perturb")
            subset_ids = root / "vcd_ids.json"
            subset_ids.write_text(json.dumps([FIXTURE_TEST_SAMPLE_IDS[0]]), encoding="utf-8")
            summary = run_inference(
                FakeRuntime(),
                dataset_path=src,
                image_dir=img_dir,
                output_path=vcd_output,
                mode="vcd",
                baseline_path=baseline_output,
                sample_ids_file=subset_ids,
            )
            self.assertEqual(summary["total"], 1)
            self.assertEqual(summary["expected_total"], 1)
            self.assertEqual(summary["completed"], 1)
            vcd_records = read_jsonl(vcd_output, validator=validate_contract_d_record)
            self.assertEqual([record["sample_id"] for record in vcd_records], [FIXTURE_TEST_SAMPLE_IDS[0]])

            with self.assertRaisesRegex(ValueError, "sample_id set"):
                audit_outputs(
                    baseline_output,
                    perturb_output,
                    vcd_output,
                    expected_baseline=5,
                    expected_perturb=4,
                    expected_vcd=1,
                )
            audit_summary = audit_outputs(
                baseline_output,
                perturb_output,
                vcd_output,
                expected_baseline=5,
                expected_perturb=4,
                expected_vcd=1,
                allow_partial_vcd=True,
            )
            self.assertEqual(audit_summary["status"], "passed")
            self.assertTrue(audit_summary["partial_vcd"])
            self.assertEqual(audit_summary["counts"], {"baseline": 5, "perturb": 4, "vcd": 1})
            self.assertEqual(audit_summary["expected_totals"]["vcd"], 1)
            self.assertEqual(audit_summary["v0_copy_parity"]["checked"], 0)
            auto_partial = audit_outputs(
                baseline_output,
                perturb_output,
                vcd_output,
                expected_baseline=5,
                expected_perturb=4,
                allow_partial_vcd=True,
            )
            self.assertEqual(auto_partial["status"], "passed")
            self.assertEqual(auto_partial["expected_totals"]["vcd"], 1)
            code = runner_main(
                [
                    "audit",
                    "--baseline",
                    str(baseline_output),
                    "--perturb",
                    str(perturb_output),
                    "--vcd",
                    str(vcd_output),
                    "--expected-baseline",
                    "5",
                    "--expected-perturb",
                    "4",
                    "--expected-vcd",
                    "1",
                    "--allow-partial-vcd",
                ]
            )
            self.assertEqual(code, 0)


class Stage3FastEngineUnitTests(unittest.TestCase):
    @unittest.skipUnless(torch is not None, "torch is not installed")
    def test_vcd_one_step_shared_is_unclipped_linear_blend(self):
        orig = torch.tensor([[-5.0, 10.0, 2.0]])
        noisy = torch.tensor([[5.0, -3.0, 1.0]])
        blended = vcd_one_step_shared(orig, noisy, alpha=2.0, beta=0.1)
        expected = (1.0 + 2.0) * orig - 2.0 * noisy
        self.assertTrue(torch.allclose(blended, expected, atol=1e-6))
        self.assertTrue(torch.isfinite(blended).all())
        self.assertAlmostEqual(float(blended[0, 0].item()), -25.0, places=5)
        self.assertAlmostEqual(float(blended[0, 1].item()), 36.0, places=5)
        identity = vcd_one_step_shared(orig, noisy, alpha=0.0)
        self.assertTrue(torch.allclose(identity, orig, atol=1e-6))
        with self.assertRaises(ValueError):
            vcd_one_step_shared(orig, noisy, alpha=-0.1)
        with self.assertRaises(ValueError):
            vcd_one_step_shared(orig, noisy, alpha=float("nan"))
        with self.assertRaises(ValueError):
            vcd_one_step_shared(orig, noisy, alpha=1.0, beta=1.5)
        with self.assertRaises(ValueError):
            vcd_one_step_shared(orig, noisy[0], alpha=1.0)

    @unittest.skipUnless(torch is not None, "torch is not installed")
    def test_vcd_schedule_helpers_use_lru_cache(self):
        build_sigmoid_schedule.cache_clear()
        noise_seed.cache_clear()
        try:
            first_schedule = build_sigmoid_schedule()
            second_schedule = build_sigmoid_schedule()
            self.assertIs(first_schedule, second_schedule)
            self.assertEqual(build_sigmoid_schedule.cache_info().misses, 1)
            self.assertGreaterEqual(build_sigmoid_schedule.cache_info().hits, 1)
            first_seed = noise_seed(42, "sample-a")
            second_seed = noise_seed(42, "sample-a")
            self.assertEqual(first_seed, second_seed)
            self.assertNotEqual(first_seed, noise_seed(42, "sample-b"))
            self.assertEqual(noise_seed.cache_info().misses, 2)
            self.assertGreaterEqual(noise_seed.cache_info().hits, 1)
        finally:
            build_sigmoid_schedule.cache_clear()
            noise_seed.cache_clear()

    @unittest.skipUnless(torch is not None, "torch is not installed")
    def test_probs_token_id_lookup_uses_lru_cache_and_returns_copies(self):
        find_single_token_ids.cache_clear()
        try:
            tokenizer = FakeTokenizer()
            first = find_single_token_ids(tokenizer, YES_TOKEN_VARIANTS)
            first.append(999)
            second = find_single_token_ids(tokenizer, YES_TOKEN_VARIANTS)
            self.assertEqual(second, [11, 12, 15])
            info = find_single_token_ids.cache_info()
            self.assertEqual(info.misses, 1)
            self.assertGreaterEqual(info.hits, 1)
        finally:
            find_single_token_ids.cache_clear()

        class UnhashableTokenizer(FakeTokenizer):
            __hash__ = None

        unhashable = UnhashableTokenizer()
        self.assertEqual(
            find_single_token_ids(unhashable, YES_TOKEN_VARIANTS),
            [11, 12, 15],
        )

    def test_average_yes_no_probs_keeps_contract_d_fields(self):
        combined = average_yes_no_probs((make_probs(0.2), make_probs(0.8)))
        self.assertAlmostEqual(combined["p_yes"], 0.5, places=9)
        self.assertAlmostEqual(combined["p_no"], 0.5, places=9)
        self.assertAlmostEqual(combined["p_yes_raw"], 0.45, places=9)
        self.assertAlmostEqual(
            combined["margin"],
            combined["logit_yes"] - combined["logit_no"],
            places=9,
        )
        self.assertEqual(combined["variant_count"], 2)
        self.assertEqual(combined["yes_token_ids"], [11])
        self.assertEqual(combined["no_token_ids"], [14])
        with self.assertRaises(ValueError):
            average_yes_no_probs(())
        with self.assertRaises(ValueError):
            average_yes_no_probs(({"p_yes": 1.2},))
        with self.assertRaises(ValueError):
            average_yes_no_probs(({"p_yes": float("nan")},))


@unittest.skipUnless(torch is not None and Image is not None, "torch and PIL are required")
class Stage3RuntimeFastPathTests(unittest.TestCase):
    def _write_image(self, root):
        path = Path(root) / "in.png"
        Image.new("RGB", (6, 4), (10, 20, 30)).save(path)
        return path

    def _make_runtime(self, processor, model, slug="smolvlm2-2.2b-instruct"):
        runtime = HallusionModelRuntime(slug, env="local", device="cpu")
        runtime._adapter = types.SimpleNamespace(
            _processor=processor,
            _model=model,
            _dtype=torch.float32,
        )
        runtime._torch = torch
        return runtime

    def test_score_and_vcd_forward_use_logits_to_keep_last_token(self):
        class TrimmedScoreModel(StubScoreModel):
            def __call__(self, **kwargs):
                output = super().__call__(**kwargs)
                if kwargs.get("logits_to_keep") == 1:
                    output.logits = output.logits[:, -1:, :]
                return output

        with tempfile.TemporaryDirectory() as folder:
            image_path = self._write_image(folder)
            model = TrimmedScoreModel()
            processor = StubAutoProcessor(image_key="pixel_values")
            runtime = self._make_runtime(processor, model)
            probs = runtime.score_yesno("Is it yes?", image_path)
            self.assertGreater(probs["p_yes"], 0.5)
            self.assertEqual(model.calls[-1]["logits_to_keep"], 1)
            self.assertEqual(tuple(model.calls[-1]["input_ids"].shape), (1, 3))

            vcd_model = StubVcdModel("pixel_values")
            vcd_runtime = self._make_runtime(StubAutoProcessor(image_key="pixel_values"), vcd_model)
            result = vcd_runtime.vcd_generate("Is it yes?", image_path, max_new_tokens=1, sample_id="s1")
            self.assertEqual(result["raw_response"], "Yes")
            self.assertIn("logits_to_keep", vcd_model.forward_calls[0]["keys"])

    def test_image_cache_reuses_346_slot_lru_and_invalidates_on_change(self):
        self.assertEqual(IMAGE_CACHE_MAXSIZE, 346)
        clear_image_cache()
        try:
            runtime = HallusionModelRuntime("smolvlm2-2.2b-instruct", env="local", device="cpu")
            with tempfile.TemporaryDirectory() as folder:
                image_path = self._write_image(folder)
                first = runtime._load_pil_image(image_path, None)
                second = runtime._load_pil_image(image_path, None)
                self.assertIs(first, second)
                info = image_cache_info()
                self.assertEqual(info.misses, 1)
                self.assertGreaterEqual(info.hits, 1)
                self.assertLessEqual(info.currsize, IMAGE_CACHE_MAXSIZE)
                replacement = Path(folder) / "replacement.png"
                Image.new("RGB", (11, 7), (200, 100, 50)).save(replacement)
                replacement.replace(image_path)
                third = runtime._load_pil_image(image_path, None)
                self.assertIsNot(first, third)
                self.assertEqual(third.size, (11, 7))
                self.assertGreaterEqual(image_cache_info().misses, 2)
        finally:
            clear_image_cache()

    def test_sym_pilot_averages_standard_and_mirrored_prompts(self):
        with tempfile.TemporaryDirectory() as folder:
            image_path = self._write_image(folder)
            model = StubScoreModel()
            processor = StubAutoProcessor(image_key="pixel_values")
            runtime = self._make_runtime(processor, model)
            result = runtime.sym_pilot_yesno(
                "Is it yes?\nAnswer with Yes or No only.",
                image_path,
            )
            self.assertEqual(len(model.calls), 2)
            self.assertEqual(len(processor.calls), 2)
            self.assertIn("No or Yes", processor.calls[1]["text"])
            self.assertIn("Yes or No", processor.calls[0]["text"])
            probs = result["yes_no_probs"]
            self.assertEqual(probs["variant_count"], 2)
            self.assertAlmostEqual(probs["p_yes"] + probs["p_no"], 1.0, places=9)
            self.assertAlmostEqual(
                probs["margin"],
                probs["logit_yes"] - probs["logit_no"],
                places=9,
            )
            self.assertEqual(result["raw_response"], "Yes")
            self.assertEqual(result["prompt"], build_mirrored_prompt("Is it yes?\nAnswer with Yes or No only."))

    def test_vcd_fast_generate_uses_two_forwards_and_inference_mode(self):
        class InferenceAwareVcdModel(StubVcdModel):
            def __init__(self, image_key):
                super().__init__(image_key)
                self.inference_flags = []

            def __call__(self, **kwargs):
                self.inference_flags.append(torch.is_inference_mode_enabled())
                return super().__call__(**kwargs)

        with tempfile.TemporaryDirectory() as folder:
            image_path = self._write_image(folder)
            model = InferenceAwareVcdModel("pixel_values")
            runtime = self._make_runtime(StubAutoProcessor(image_key="pixel_values"), model)
            result = runtime.vcd_fast_generate(
                "Is it yes?",
                image_path,
                alpha=1.0,
                beta=0.1,
                noise_step=500,
                seed=42,
                sample_id="s1",
            )
            self.assertEqual(result["raw_response"], "Yes")
            self.assertEqual(result["generated_tokens"], 1)
            self.assertGreater(result["yes_no_probs"]["p_yes"], 0.9)
            self.assertEqual(len(model.prepare_calls), 2)
            self.assertEqual(len(model.forward_calls), 2)
            self.assertEqual(model.inference_flags, [True, True])
            for call in model.prepare_calls:
                self.assertTrue(call["is_first_iteration"])
                self.assertIsNone(call["next_sequence_length"])
                self.assertTrue(call["has_image_key"])
            for call in model.forward_calls:
                self.assertIn("logits_to_keep", call["keys"])
                self.assertNotIn("num_logits_to_keep", call["keys"])
            with self.assertRaises(ModelInputError):
                runtime.vcd_fast_generate("Is it yes?", None)


@unittest.skipUnless(Image is not None, "PIL is not installed")
class Stage3RunnerModeTests(unittest.TestCase):
    def _run_baseline_and_perturb(self, root, src, img_dir):
        baseline_output = root / "baseline.jsonl"
        perturb_output = root / "perturb.jsonl"
        run_inference(FakeRuntime(), dataset_path=src, image_dir=img_dir, output_path=baseline_output, mode="baseline")
        run_inference(FakeRuntime(), dataset_path=src, image_dir=img_dir, output_path=perturb_output, mode="perturb")
        return baseline_output, perturb_output

    def test_vcd_fast_runner_mode_writes_contract_d_and_audits(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, img_dir = write_fixture_dataset(root)
            baseline_output, perturb_output = self._run_baseline_and_perturb(root, src, img_dir)
            baseline_records = {
                record["sample_id"]: record
                for record in read_jsonl(baseline_output, validator=validate_contract_a_record)
            }
            output = root / "vcd_fast.jsonl"
            runtime = FakeRuntime()
            summary = run_inference(
                runtime,
                dataset_path=src,
                image_dir=img_dir,
                output_path=output,
                mode="vcd_fast",
                baseline_path=baseline_output,
                alpha=0.4,
                noise_step=400,
            )
            self.assertEqual((summary["total"], summary["completed"], summary["failed"]), (5, 5, 0))
            self.assertEqual(len(runtime.vcd_fast_calls), 4)
            self.assertEqual(runtime.vcd_calls, [])
            for call in runtime.vcd_fast_calls:
                self.assertEqual((call["alpha"], call["noise_step"]), (0.4, 400))
                self.assertEqual(call["seed"], 42)
            records = read_jsonl(output, validator=validate_contract_d_record)
            self.assertEqual(len(records), 5)
            for record in records:
                self.assertEqual(record["mode"], "vcd")
                self.assertEqual(record["engine"], "vcd_fast")
                self.assertEqual(record["vcd_config"]["alpha"], 0.4)
                self.assertEqual(record["vcd_config"]["noise_step"], 400)
                if record["visual_input"] == 0:
                    self.assertFalse(record["vcd_config"]["applied"])
                    base = baseline_records[record["sample_id"]]
                    self.assertEqual(record["raw_response"], base["raw_response"])
                    self.assertEqual(record["yes_no_probs"], base["yes_no_probs"])
                else:
                    self.assertTrue(record["vcd_config"]["applied"])
                    self.assertEqual(record["raw_response"], "Yes")
            audit = audit_outputs(
                baseline_output,
                perturb_output,
                output,
                expected_baseline=5,
                expected_perturb=4,
                expected_vcd=5,
            )
            self.assertEqual(audit["status"], "passed")

    def test_sym_pilot_runner_mode_averages_and_validates_contract_d(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, img_dir = write_fixture_dataset(root)
            baseline_output, perturb_output = self._run_baseline_and_perturb(root, src, img_dir)
            output = root / "sym_pilot.jsonl"
            runtime = FakeRuntime()
            summary = run_inference(
                runtime,
                dataset_path=src,
                image_dir=img_dir,
                output_path=output,
                mode="sym_pilot",
                baseline_path=baseline_output,
            )
            self.assertEqual((summary["total"], summary["completed"], summary["failed"]), (5, 5, 0))
            self.assertEqual(len(runtime.sym_pilot_calls), 4)
            records = read_jsonl(output, validator=validate_contract_d_record)
            self.assertEqual(len(records), 5)
            for record in records:
                self.assertEqual(record["mode"], "vcd")
                self.assertEqual(record["engine"], "sym_pilot")
                self.assertEqual(record["sym_pilot_config"]["prompt_variants"], ["standard", "mirrored"])
                self.assertEqual(record["sym_pilot_config"]["aggregation"], "mean")
                if record["visual_input"] == 0:
                    self.assertFalse(record["vcd_config"]["applied"])
                else:
                    self.assertTrue(record["vcd_config"]["applied"])
                    probs = record["yes_no_probs"]
                    self.assertAlmostEqual(probs["p_yes"], 0.5, places=6)
                    self.assertAlmostEqual(probs["p_no"], 0.5, places=6)
            audit = audit_outputs(
                baseline_output,
                perturb_output,
                output,
                expected_baseline=5,
                expected_perturb=4,
                expected_vcd=5,
            )
            self.assertEqual(audit["status"], "passed")

    def test_sym_pilot_fallback_without_native_method_scores_two_prompts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, img_dir = write_fixture_dataset(root)
            baseline_output = root / "baseline.jsonl"
            run_inference(FakeRuntime(), dataset_path=src, image_dir=img_dir, output_path=baseline_output, mode="baseline")
            delegate = FakeRuntime()
            score_only = types.SimpleNamespace(
                spec=delegate.spec,
                build_prompt=delegate.build_prompt,
                runtime_info=delegate.runtime_info,
                generate_yesno=delegate.generate_yesno,
                score_yesno=delegate.score_yesno,
            )
            output = root / "sym_fallback.jsonl"
            summary = run_inference(
                score_only,
                dataset_path=src,
                image_dir=img_dir,
                output_path=output,
                mode="sym_pilot",
                baseline_path=baseline_output,
            )
            self.assertEqual(summary["completed"], 5)
            self.assertEqual(len(delegate.score_calls), 8)
            prompts = [call["prompt"] for call in delegate.score_calls]
            self.assertTrue(any("No or Yes" in prompt for prompt in prompts))
            records = read_jsonl(output, validator=validate_contract_d_record)
            visual = [record for record in records if record["visual_input"] != 0]
            self.assertEqual({record["engine"] for record in records}, {"sym_pilot"})
            for record in visual:
                self.assertAlmostEqual(record["yes_no_probs"]["p_yes"], 0.6, places=6)
                self.assertEqual(record["raw_response"], "Yes")

    def test_resume_fast_modes_skip_completed_and_reject_cross_engine(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src, img_dir = write_fixture_dataset(root)
            baseline_output = root / "baseline.jsonl"
            run_inference(
                FakeRuntime(),
                dataset_path=src,
                image_dir=img_dir,
                output_path=baseline_output,
                mode="baseline",
            )
            for mode in ("vcd_fast", "sym_pilot"):
                output = root / f"{mode}.jsonl"
                runtime = FakeRuntime()
                run_inference(
                    runtime,
                    dataset_path=src,
                    image_dir=img_dir,
                    output_path=output,
                    mode=mode,
                    baseline_path=baseline_output,
                )
                resumed_runtime = FakeRuntime()
                resumed = run_inference(
                    resumed_runtime,
                    dataset_path=src,
                    image_dir=img_dir,
                    output_path=output,
                    mode=mode,
                    baseline_path=baseline_output,
                    resume=True,
                )
                self.assertEqual((resumed["skipped"], resumed["completed"], resumed["failed"]), (5, 0, 0))
                self.assertEqual(resumed_runtime.vcd_fast_calls, [])
                self.assertEqual(resumed_runtime.sym_pilot_calls, [])
                other_mode = "sym_pilot" if mode == "vcd_fast" else "vcd_fast"
                with self.assertRaisesRegex(ValueError, "engine"):
                    run_inference(
                        FakeRuntime(),
                        dataset_path=src,
                        image_dir=img_dir,
                        output_path=output,
                        mode=other_mode,
                        baseline_path=baseline_output,
                        resume=True,
                    )
            sym_output = root / "sym_pilot.jsonl"
            tampered = read_jsonl(sym_output)
            for record in tampered:
                record["sym_pilot_config"] = {"prompt_variants": ["standard"], "aggregation": "mean"}
            write_jsonl(root / "tampered_sym.jsonl", tampered, validator=validate_contract_d_record)
            with self.assertRaisesRegex(ValueError, "sym_pilot_config"):
                run_inference(
                    FakeRuntime(),
                    dataset_path=src,
                    image_dir=img_dir,
                    output_path=root / "tampered_sym.jsonl",
                    mode="sym_pilot",
                    baseline_path=baseline_output,
                    resume=True,
                )

    def test_fsync_is_batched_every_25_rows_and_sha_cache_reuses_stat(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = []
            for index in range(30):
                rows.append(
                    {
                        "category": "VS",
                        "subcategory": "chart",
                        "visual_input": "0",
                        "set_id": str(index),
                        "figure_id": "0",
                        "question_id": "0",
                        "question": f"Is statement {index} correct?",
                        "gt_answer": "1",
                        "gt_answer_details": "synthetic fixture",
                        "filename": None,
                    }
                )
            src = root / "HallusionBench.json"
            src.write_text(json.dumps(rows), encoding="utf-8")
            output = root / "baseline30.jsonl"
            runtime = FakeRuntime()
            with mock.patch("worker.hallusion.runner.os.fsync") as fsync_mock:
                summary = run_inference(
                    runtime,
                    dataset_path=src,
                    output_path=output,
                    mode="baseline",
                )
            self.assertEqual(summary["completed"], 30)
            # 1 atomic empty-file init + one batch at row 25 + final partial batch of 5.
            self.assertEqual(fsync_mock.call_count, 3)
            records = read_jsonl(output, validator=validate_contract_a_record)
            self.assertEqual(len(records), 30)

            _sha256_file.cache_clear()
            try:
                image_path = root / "sha.bin"
                image_path.write_bytes(b"abc")
                first = _sha256_file(image_path)
                self.assertEqual(first, hashlib.sha256(b"abc").hexdigest())
                second = _sha256_file(image_path)
                self.assertEqual(second, first)
                info = _sha256_file.cache_info()
                self.assertEqual(info.misses, 1)
                self.assertGreaterEqual(info.hits, 1)
                image_path.write_bytes(b"abcd")
                third = _sha256_file(image_path)
                self.assertEqual(third, hashlib.sha256(b"abcd").hexdigest())
                self.assertNotEqual(third, first)
                self.assertGreaterEqual(_sha256_file.cache_info().misses, 2)
            finally:
                _sha256_file.cache_clear()


QWEN25_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"


def write_qwen25_models_config(
    root,
    *,
    adapter="qwen2_5_vl",
    slug="qwen2.5-vl-7b-instruct",
    repo_id="Qwen/Qwen2.5-VL-7B-Instruct",
):
    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).resolve().parents[2] / "worker" / "hallusion" / "models.json"
    config = json.loads(source.read_text(encoding="utf-8-sig"))
    config["models"].append(
        {
            "slug": slug,
            "label": "Qwen2.5-VL 7B Instruct",
            "repo_id": repo_id,
            "revision": QWEN25_REVISION,
            "adapter": adapter,
            "params": "7B",
            "default_dtype": "bfloat16",
            "supports_text_only": True,
            "python_env": None,
            "trust_remote_code": False,
        }
    )
    target = root_path / "models.json"
    target.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    return target, slug


class StubQwen25Processor(StubMMHalProcessor):
    def __init__(self, *, direct=True):
        super().__init__(fail_text=False)
        self.direct = direct
        self.template_calls = []

    def apply_chat_template(
        self,
        messages,
        tokenize=False,
        add_generation_prompt=True,
        return_tensors=None,
        return_dict=None,
    ):
        self.template_calls.append(
            {
                "tokenize": tokenize,
                "return_tensors": return_tensors,
                "return_dict": return_dict,
            }
        )
        if tokenize:
            if not self.direct:
                raise TypeError("processor does not support tokenized chat templates")
            return RejectingBatch(
                {
                    "input_ids": torch.tensor([[5, 6, 7]], dtype=torch.long),
                    "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
                    "pixel_values": torch.full((1, 2, 2, 2), 0.5, dtype=torch.float32),
                    "image_grid_thw": torch.tensor([[1, 2, 2]], dtype=torch.long),
                }
            )
        return "qwen25 prompt"

    def __call__(self, text=None, images=None, padding=True, return_tensors="pt", **kwargs):
        self.calls.append({"text": text, "images": images})
        data = {
            "input_ids": torch.tensor([[5, 6, 7]], dtype=torch.long),
            "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
        }
        if images is not None:
            data["pixel_values"] = torch.full((1, 2, 2, 2), 0.5, dtype=torch.float32)
            data["image_grid_thw"] = torch.tensor([[1, 2, 2]], dtype=torch.long)
        return RejectingBatch(data)


@unittest.skipUnless(torch is not None and Image is not None, "torch and PIL are required")
class Stage3Qwen25SupportTests(unittest.TestCase):
    def _write_image(self, root):
        path = Path(root) / "qwen25.png"
        Image.new("RGB", (6, 4), (10, 20, 30)).save(path)
        return path

    def test_qwen25_profile_config_factory_and_aliases(self):
        profile = MMHAL_MODELS["qwen2.5-vl-7b-instruct"]
        self.assertEqual(profile.repo, "Qwen/Qwen2.5-VL-7B-Instruct")
        self.assertEqual(profile.revision, QWEN25_REVISION)
        self.assertEqual(profile.architecture, "qwen2_5_vl")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config_path, slug = write_qwen25_models_config(root, adapter="qwen2.5-vl")
            runtime = HallusionModelRuntime(slug, env="kaggle", device="cuda:0", models_path=config_path)
            self.assertEqual(runtime.spec["revision"], QWEN25_REVISION)
            adapter = runtime._create_adapter()
            self.assertIsInstance(adapter, MMHalModelAdapter)
            self.assertEqual(adapter.profile.architecture, "qwen2_5_vl")
            self.assertEqual(adapter.profile.repo, "Qwen/Qwen2.5-VL-7B-Instruct")
            self.assertTrue(adapter.allow_float16_fallback)

            alias_path, alias_slug = write_qwen25_models_config(
                root / "alias", adapter="qwen3", slug="qwen25-alias"
            )
            alias_runtime = HallusionModelRuntime(
                alias_slug, env="kaggle", device="cuda:0", models_path=alias_path
            )
            alias_adapter = alias_runtime._create_adapter()
            self.assertEqual(alias_adapter.profile.architecture, "qwen2_5_vl")

    def test_qwen25_loader_uses_qwen2_5_class_with_bf16_guard_and_fp16_fallback(self):
        calls = []

        class FakeQwen25:
            @classmethod
            def from_pretrained(cls, repo, **kwargs):
                calls.append((repo, kwargs))
                if kwargs.get("attn_implementation") == "sdpa":
                    raise ValueError("sdpa unsupported on this runtime")
                model = cls()
                model.repo = repo
                return model

            def eval(self):
                return self

        class FakeQwen3:
            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                raise AssertionError("Qwen3 loader must not be used for Qwen2.5-VL")

        class FakeAutoModelForCausalLM:
            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                raise AssertionError("Phi4 loader must not be used for Qwen2.5-VL")

        class FakeProcessor:
            @classmethod
            def from_pretrained(cls, repo, **kwargs):
                return types.SimpleNamespace(repo=repo)

        fake_transformers = types.ModuleType("transformers")
        fake_transformers.AutoModelForCausalLM = FakeAutoModelForCausalLM
        fake_transformers.AutoProcessor = FakeProcessor
        fake_transformers.Qwen3VLForConditionalGeneration = FakeQwen3
        fake_transformers.Qwen2_5_VLForConditionalGeneration = FakeQwen25
        gib = 1024 ** 3
        with mock.patch.dict(sys.modules, {"transformers": fake_transformers}), mock.patch.object(
            torch.cuda, "is_available", return_value=True
        ), mock.patch.object(
            torch.cuda, "device", return_value=contextlib.nullcontext()
        ), mock.patch.object(
            torch.cuda, "mem_get_info", return_value=(16 * gib, 16 * gib)
        ), mock.patch.object(
            torch.cuda, "is_bf16_supported", return_value=False
        ), mock.patch.object(
            torch.cuda, "empty_cache"
        ):
            strict = MMHalModelAdapter(
                MMHAL_MODELS["qwen2.5-vl-7b-instruct"],
                device="cuda:0",
                cache_dir=None,
                local_files_only=True,
            )
            with self.assertRaises(ModelAdapterError):
                strict.load()
            self.assertEqual(calls, [])
            strict.close()

            fallback = MMHalModelAdapter(
                MMHAL_MODELS["qwen2.5-vl-7b-instruct"],
                device="cuda:0",
                cache_dir=None,
                local_files_only=True,
                allow_float16_fallback=True,
            )
            fallback.load()
            self.assertIsNotNone(fallback._model)
            self.assertEqual(
                [(repo, call["dtype"], call["attn_implementation"]) for repo, call in calls],
                [
                    ("Qwen/Qwen2.5-VL-7B-Instruct", torch.float16, "sdpa"),
                    ("Qwen/Qwen2.5-VL-7B-Instruct", torch.float16, "eager"),
                ],
            )
            for _, call in calls:
                self.assertEqual(call["revision"], QWEN25_REVISION)
                self.assertEqual(call["device_map"], "auto")
                self.assertEqual(call["max_memory"][0], max(4 * gib, 16 * gib - int(1.5 * gib)))
            fallback.close()

    def test_qwen25_runtime_prepare_direct_template_and_processor_fallback(self):
        for direct in (True, False):
            with self.subTest(direct=direct), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                image_path = self._write_image(root)
                config_path, slug = write_qwen25_models_config(root)
                runtime = HallusionModelRuntime(
                    slug, env="kaggle", device="cpu", models_path=config_path
                )
                processor = StubQwen25Processor(direct=direct)
                model = StubScoreModel()
                runtime._adapter = types.SimpleNamespace(
                    _processor=processor,
                    _model=model,
                    _dtype=torch.float32,
                )
                runtime._torch = torch
                probs = runtime.score_yesno("Is it yes?", image_path)
                self.assertGreater(probs["p_yes"], 0.5)
                call = model.calls[-1]
                self.assertIn("pixel_values", call)
                self.assertIn("image_grid_thw", call)
                self.assertTrue(any(entry["tokenize"] is True for entry in processor.template_calls))
                if direct:
                    self.assertEqual(processor.calls, [])
                else:
                    self.assertTrue(processor.calls[-1]["images"])
                    self.assertTrue(any(entry["tokenize"] is False for entry in processor.template_calls))

    def test_qwen25_adapter_generate_and_vcd_fast_image_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image_path = self._write_image(root)
            adapter = MMHalModelAdapter(
                MMHAL_MODELS["qwen2.5-vl-7b-instruct"],
                device="cpu",
                cache_dir=None,
                local_files_only=True,
            )
            adapter._torch = torch
            adapter._model = StubGenerateModel()
            adapter._processor = StubQwen25Processor(direct=True)
            result = adapter.generate(
                GenerationRequest(
                    sample_id="s1",
                    question="Is it yes?",
                    image_path=image_path,
                    max_new_tokens=2,
                )
            )
            self.assertEqual(result.raw_response, "Yes")
            self.assertEqual(result.prompt, "qwen25 prompt")
            self.assertIn("pixel_values", adapter._model.calls[-1])
            self.assertIn("image_grid_thw", adapter._model.calls[-1])
            adapter.close()

            config_path, slug = write_qwen25_models_config(root)
            runtime = HallusionModelRuntime(
                slug, env="kaggle", device="cpu", models_path=config_path
            )
            processor = StubQwen25Processor(direct=True)
            vcd_model = StubVcdModel("pixel_values")
            runtime._adapter = types.SimpleNamespace(
                _processor=processor,
                _model=vcd_model,
                _dtype=torch.float32,
            )
            runtime._torch = torch
            fast = runtime.vcd_fast_generate(
                "Is it yes?",
                image_path,
                alpha=1.0,
                beta=0.1,
                noise_step=500,
                seed=42,
                sample_id="s1",
            )
            self.assertEqual(fast["raw_response"], "Yes")
            self.assertGreater(fast["yes_no_probs"]["p_yes"], 0.9)
            self.assertEqual(len(vcd_model.forward_calls), 2)
            self.assertIn("pixel_values", vcd_model.forward_calls[0]["keys"])
            self.assertIn("image_grid_thw", vcd_model.forward_calls[0]["keys"])


@unittest.skipUnless(torch is not None, "torch is required")
class Stage3MMHalEngineTests(unittest.TestCase):
    def _run_qwen_load(self, fake_qwen, *, available_gib=16):
        class FakeAutoModelForCausalLM:
            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                raise AssertionError("Phi4 path should not be used")

        class FakeProcessor:
            @classmethod
            def from_pretrained(cls, repo, **kwargs):
                return types.SimpleNamespace(repo=repo)

        fake_transformers = types.ModuleType("transformers")
        fake_transformers.AutoModelForCausalLM = FakeAutoModelForCausalLM
        fake_transformers.AutoProcessor = FakeProcessor
        fake_transformers.Qwen3VLForConditionalGeneration = fake_qwen
        gib = 1024 ** 3
        adapter = MMHalModelAdapter(
            MMHAL_MODELS["qwen3-vl-4b-instruct"],
            device="cuda:0",
            cache_dir=None,
            local_files_only=True,
        )
        with mock.patch.dict(sys.modules, {"transformers": fake_transformers}), mock.patch.object(
            torch.cuda, "is_available", return_value=True
        ), mock.patch.object(
            torch.cuda, "device", return_value=contextlib.nullcontext()
        ), mock.patch.object(
            torch.cuda, "mem_get_info", return_value=(available_gib * gib, available_gib * gib)
        ), mock.patch.object(
            torch.cuda, "is_bf16_supported", return_value=True
        ), mock.patch.object(
            torch.cuda, "empty_cache"
        ):
            adapter.load()
            self.assertIsNotNone(adapter._model)
            adapter.close()
        return adapter

    def test_mmhal_gpu_budget_formula_removes_8gib_cap(self):
        calls = []

        class FakeQwen3:
            @classmethod
            def from_pretrained(cls, repo, **kwargs):
                calls.append(kwargs)
                return cls()

            def __init__(self):
                self.repo = ""

            def eval(self):
                return self

        self._run_qwen_load(FakeQwen3, available_gib=16)
        gib = 1024 ** 3
        expected_budget = max(4 * gib, 16 * gib - int(1.5 * gib))
        self.assertEqual(calls[0]["max_memory"][0], expected_budget)
        self.assertGreater(expected_budget, 8 * gib)
        self.assertEqual(calls[0]["attn_implementation"], "sdpa")

    def test_mmhal_qwen3_sdpa_falls_back_to_eager(self):
        calls = []

        class FakeQwen3:
            @classmethod
            def from_pretrained(cls, repo, **kwargs):
                calls.append(kwargs)
                if kwargs.get("attn_implementation") == "sdpa":
                    raise ValueError("sdpa unsupported on this runtime")
                return cls()

            def __init__(self):
                self.repo = ""

            def eval(self):
                return self

        self._run_qwen_load(FakeQwen3, available_gib=12)
        self.assertEqual([call["attn_implementation"] for call in calls], ["sdpa", "eager"])

    def test_mmhal_generate_uses_inference_mode_without_per_sample_empty_cache(self):
        class InferenceAwareGenerateModel(StubGenerateModel):
            def __init__(self):
                super().__init__()
                self.inference_flags = []

            def generate(self, **kwargs):
                self.inference_flags.append(torch.is_inference_mode_enabled())
                return super().generate(**kwargs)

        adapter = MMHalModelAdapter(
            MMHAL_MODELS["qwen3-vl-4b-instruct"],
            device="cpu",
            cache_dir=None,
            local_files_only=True,
        )
        adapter._torch = torch
        adapter._model = InferenceAwareGenerateModel()
        adapter._processor = StubMMHalProcessor(fail_text=True)
        with mock.patch.object(torch.cuda, "is_available", return_value=True), mock.patch.object(
            torch.cuda, "empty_cache"
        ) as empty_cache:
            for index in range(3):
                result = adapter.generate(
                    GenerationRequest(
                        sample_id=f"s{index}",
                        question="Is it yes?",
                        max_new_tokens=2,
                        allow_text_only=True,
                    )
                )
                self.assertEqual(result.raw_response, "Yes")
            self.assertEqual(adapter._model.inference_flags, [True, True, True])
            empty_cache.assert_not_called()
            adapter.close()
            empty_cache.assert_called_once()


if __name__ == "__main__":
    unittest.main()
