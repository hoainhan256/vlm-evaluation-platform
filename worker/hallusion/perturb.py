from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Sequence

GRAY_PIXEL_VALUE = 128
SWAP_SEED = 42
VISUAL_INPUTS = frozenset({1, 2})


def make_gray_image(image: Image.Image | str | Path) -> Image.Image:
    from PIL import Image

    if isinstance(image, Image.Image):
        source = image
    else:
        with Image.open(image) as opened:
            source = opened.convert("RGB")
    width, height = source.size
    return Image.new("RGB", (width, height), (GRAY_PIXEL_VALUE, GRAY_PIXEL_VALUE, GRAY_PIXEL_VALUE))


def _is_visual(sample: Any) -> bool:
    metadata = getattr(sample, "metadata", {}) or {}
    return metadata.get("visual_input") in VISUAL_INPUTS


def _has_image(sample: Any) -> bool:
    image_path = getattr(sample, "image_path", None)
    return image_path is not None and Path(image_path).is_file()


def build_swap_map(samples: Sequence[Any], seed: int = SWAP_SEED) -> dict[str, dict[str, Any]]:
    visual = [sample for sample in samples if _is_visual(sample)]
    eligible = [sample for sample in visual if _has_image(sample)]
    if not eligible:
        return {}
    rng = random.Random(seed)
    swap_map: dict[str, dict[str, Any]] = {}
    for sample in eligible:
        sample_meta = sample.metadata
        candidates = [
            other
            for other in eligible
            if other.sample_id != sample.sample_id
            and other.metadata.get("set_id") != sample_meta.get("set_id")
            and other.metadata.get("subcategory") != sample_meta.get("subcategory")
        ]
        if not candidates:
            raise ValueError(
                f"No swap candidate differs in set_id and subcategory for sample {sample.sample_id}"
            )
        chosen = candidates[rng.randrange(len(candidates))]
        entry: dict[str, Any] = {
            "swap_source_sample_id": chosen.sample_id,
            "swap_source_set_id": str(chosen.metadata.get("set_id")),
            "swap_seed": seed,
        }
        source_group = chosen.metadata.get("group_id")
        if isinstance(source_group, str) and source_group.strip():
            entry["swap_source_group_id"] = source_group.strip()
        swap_map[sample.sample_id] = entry
    return swap_map
