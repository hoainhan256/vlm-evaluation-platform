from __future__ import annotations

from typing import Any

YES_TOKEN_VARIANTS = ("Yes", "yes", " Yes", " yes", "YES")
NO_TOKEN_VARIANTS = ("No", "no", " No", " no", "NO")


def find_single_token_ids(tokenizer: Any, variants: tuple[str, ...]) -> list[int]:
    found: list[int] = []
    unk_id = getattr(tokenizer, "unk_token_id", None)
    for variant in variants:
        token_id = tokenizer.convert_tokens_to_ids(variant)
        if isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0:
            continue
        if unk_id is not None and token_id == unk_id:
            continue
        try:
            encoded = tokenizer.encode(variant, add_special_tokens=False)
        except Exception:
            encoded = []
        if len(encoded) != 1 or encoded[0] != token_id:
            continue
        if token_id not in found:
            found.append(token_id)
    return sorted(found)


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
    floor = torch.full_like(log_p_yes, -1e12)
    log_p_yes = torch.where(torch.isfinite(log_p_yes), log_p_yes, floor)
    log_p_no = torch.where(torch.isfinite(log_p_no), log_p_no, floor)
    margin = log_p_yes - log_p_no
    p_yes = torch.sigmoid(margin)
    p_no = 1.0 - p_yes
    p_yes_raw = torch.exp(log_p_yes).clamp(0.0, 1.0)
    p_no_raw = torch.exp(log_p_no).clamp(0.0, 1.0)
    return {
        "p_yes": float(p_yes.item()),
        "p_no": float(p_no.item()),
        "p_yes_raw": float(p_yes_raw.item()),
        "p_no_raw": float(p_no_raw.item()),
        "logit_yes": float(log_p_yes.item()),
        "logit_no": float(log_p_no.item()),
        "margin": float(margin.item()),
        "yes_token_ids": yes_ids,
        "no_token_ids": no_ids,
    }
