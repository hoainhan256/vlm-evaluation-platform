from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import lru_cache
import math
from typing import Any

YES_TOKEN_VARIANTS = ("Yes", "yes", " Yes", " yes", "YES")
NO_TOKEN_VARIANTS = ("No", "no", " No", " no", "NO")
LOG_PROB_FLOOR = -100.0


def _scan_single_token_ids(tokenizer: Any, variants: tuple[str, ...]) -> tuple[int, ...]:
    found: list[int] = []
    unk_id = getattr(tokenizer, "unk_token_id", None)
    for variant in variants:
        try:
            encoded = tokenizer.encode(variant, add_special_tokens=False)
        except Exception:
            continue
        if not isinstance(encoded, (list, tuple)) or len(encoded) != 1:
            continue
        token_id = encoded[0]
        if isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0:
            continue
        if unk_id is not None and token_id == unk_id:
            continue
        if token_id not in found:
            found.append(token_id)
    return tuple(sorted(found))


@lru_cache(maxsize=128)
def _find_single_token_ids_cached(tokenizer: Any, variants: tuple[str, ...]) -> tuple[int, ...]:
    return _scan_single_token_ids(tokenizer, variants)


def find_single_token_ids(tokenizer: Any, variants: tuple[str, ...]) -> list[int]:
    variants_tuple = tuple(variants)
    try:
        cached = _find_single_token_ids_cached(tokenizer, variants_tuple)
    except TypeError:
        # Unhashable tokenizer wrapper: fall back to uncached scan.
        return list(_scan_single_token_ids(tokenizer, variants_tuple))
    return list(cached)


find_single_token_ids.cache_info = _find_single_token_ids_cached.cache_info  # type: ignore[attr-defined]
find_single_token_ids.cache_clear = _find_single_token_ids_cached.cache_clear  # type: ignore[attr-defined]


def _exp_clamped(value: float) -> float:
    return math.exp(max(-745.0, min(0.0, value)))


def _sigmoid(value: float) -> float:
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(value, 745.0)))
    exp_value = math.exp(max(value, -745.0))
    return exp_value / (1.0 + exp_value)


def extract_yes_no_probs(first_token_logits: Any, tokenizer: Any) -> dict[str, Any]:
    import torch

    logits = first_token_logits
    if logits.ndim == 2:
        logits = logits[0]
    if logits.ndim != 1:
        raise ValueError(f"Expected 1D or 2D first-token logits, got shape {tuple(logits.shape)}")
    yes_ids = find_single_token_ids(tokenizer, YES_TOKEN_VARIANTS)
    no_ids = find_single_token_ids(tokenizer, NO_TOKEN_VARIANTS)
    if not yes_ids:
        raise ValueError("Tokenizer has no single-token Yes variant")
    if not no_ids:
        raise ValueError("Tokenizer has no single-token No variant")
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    device = log_probs.device
    yes_index = torch.tensor(yes_ids, dtype=torch.long, device=device)
    no_index = torch.tensor(no_ids, dtype=torch.long, device=device)
    log_p_yes = torch.logsumexp(log_probs.index_select(0, yes_index), dim=-1)
    log_p_no = torch.logsumexp(log_probs.index_select(0, no_index), dim=-1)
    floor = torch.full_like(log_p_yes, LOG_PROB_FLOOR)
    log_p_yes = torch.where(torch.isfinite(log_p_yes), log_p_yes, floor)
    log_p_no = torch.where(torch.isfinite(log_p_no), log_p_no, floor)
    logit_yes = float(log_p_yes.item())
    logit_no = float(log_p_no.item())
    margin = logit_yes - logit_no
    p_yes = _sigmoid(margin)
    p_no = 1.0 - p_yes
    p_yes_raw = min(max(_exp_clamped(logit_yes), 0.0), 1.0)
    p_no_raw = min(max(_exp_clamped(logit_no), 0.0), 1.0)
    return {
        "p_yes": p_yes,
        "p_no": p_no,
        "p_yes_raw": p_yes_raw,
        "p_no_raw": p_no_raw,
        "logit_yes": logit_yes,
        "logit_no": logit_no,
        "margin": margin,
        "yes_token_ids": yes_ids,
        "no_token_ids": no_ids,
    }


def average_yes_no_probs(probs_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Average Yes/No probability payloads across prompt variants.

    Used by the deterministic ``sym_pilot`` mode (e.g. standard versus
    answer-order mirrored prompt).  Output keeps the full Contract D payload
    shape (raw probabilities, logits and margin) so it validates unchanged.
    """
    entries = [dict(entry) for entry in probs_records]
    if not entries:
        raise ValueError("average_yes_no_probs requires at least one probability record")

    def _mean(key: str, *, default: float | None = None) -> float:
        values: list[float] = []
        for entry in entries:
            raw = entry.get(key, default)
            if raw is None or isinstance(raw, bool):
                raise ValueError(f"probability record is missing {key!r}")
            value = float(raw)
            if not math.isfinite(value):
                raise ValueError(f"probability record {key!r} must be finite")
            values.append(value)
        return sum(values) / len(values)

    p_yes_values: list[float] = []
    for entry in entries:
        raw = entry.get("p_yes")
        if raw is None or isinstance(raw, bool):
            raise ValueError("probability record is missing 'p_yes'")
        value = float(raw)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("probability record 'p_yes' must be within [0, 1]")
        p_yes_values.append(value)
    p_yes = sum(p_yes_values) / len(p_yes_values)
    p_no = 1.0 - p_yes

    p_yes_raw = _mean("p_yes_raw", default=p_yes)
    p_no_raw = _mean("p_no_raw", default=p_no)
    logit_yes = _mean("logit_yes", default=math.log(max(min(p_yes_raw, 1.0), 1e-12)))
    logit_no = _mean("logit_no", default=math.log(max(min(p_no_raw, 1.0), 1e-12)))
    margin = logit_yes - logit_no

    yes_ids: list[int] = []
    no_ids: list[int] = []
    for entry in entries:
        for target, key in ((yes_ids, "yes_token_ids"), (no_ids, "no_token_ids")):
            ids = entry.get(key)
            if isinstance(ids, list):
                for token_id in ids:
                    if isinstance(token_id, int) and not isinstance(token_id, bool) and token_id not in target:
                        target.append(token_id)

    return {
        "p_yes": p_yes,
        "p_no": p_no,
        "p_yes_raw": p_yes_raw,
        "p_no_raw": p_no_raw,
        "logit_yes": logit_yes,
        "logit_no": logit_no,
        "margin": margin,
        "yes_token_ids": yes_ids,
        "no_token_ids": no_ids,
        "variant_count": len(entries),
    }
