from __future__ import annotations

from functools import lru_cache
import hashlib
import math
from typing import Any

VCD_DEFAULT_ALPHA = 1.0
VCD_DEFAULT_BETA = 0.1
VCD_DEFAULT_NOISE_STEP = 500
VCD_DEFAULT_NUM_STEPS = 1000
VCD_SCHEDULE_NAME = "sigmoid"
VCD_BETA_MIN = 1e-5
VCD_BETA_MAX = 0.5e-2


@lru_cache(maxsize=8)
def build_sigmoid_schedule(num_steps: int = VCD_DEFAULT_NUM_STEPS) -> dict[str, Any]:
    import torch

    if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps < 1:
        raise ValueError("num_steps must be a positive integer")
    betas = torch.linspace(-6, 6, num_steps)
    betas = torch.sigmoid(betas) * (VCD_BETA_MAX - VCD_BETA_MIN) + VCD_BETA_MIN
    alphas = 1.0 - betas
    alphas_prod = torch.cumprod(alphas, dim=0)
    alphas_bar_sqrt = torch.sqrt(alphas_prod)
    one_minus_alphas_bar_sqrt = torch.sqrt(1.0 - alphas_prod)
    return {
        "betas": betas,
        "alphas": alphas,
        "alphas_prod": alphas_prod,
        "alphas_bar_sqrt": alphas_bar_sqrt,
        "one_minus_alphas_bar_sqrt": one_minus_alphas_bar_sqrt,
    }


@lru_cache(maxsize=4096)
def noise_seed(seed: int, sample_id: str) -> int:
    payload = f"{int(seed)}:{sample_id}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") % (2**63 - 1)


def add_diffusion_noise(
    image_tensor: Any,
    noise_step: int = VCD_DEFAULT_NOISE_STEP,
    *,
    seed: int,
    sample_id: str,
    num_steps: int = VCD_DEFAULT_NUM_STEPS,
) -> Any:
    import torch

    if isinstance(noise_step, bool) or not isinstance(noise_step, int) or not 0 <= noise_step < num_steps:
        raise ValueError("noise_step must be within the diffusion schedule")
    schedule = build_sigmoid_schedule(num_steps)
    generator = torch.Generator(device="cpu").manual_seed(noise_seed(seed, sample_id))
    noise = torch.randn(tuple(image_tensor.shape), generator=generator, dtype=torch.float32)
    noise = noise.to(device=image_tensor.device, dtype=image_tensor.dtype)
    sqrt_alpha_bar = schedule["alphas_bar_sqrt"][noise_step].to(
        device=image_tensor.device, dtype=image_tensor.dtype
    )
    sqrt_one_minus_alpha_bar = schedule["one_minus_alphas_bar_sqrt"][noise_step].to(
        device=image_tensor.device, dtype=image_tensor.dtype
    )
    return sqrt_alpha_bar * image_tensor + sqrt_one_minus_alpha_bar * noise


class VCDLogitsProcessor:
    def __init__(self, alpha: float = VCD_DEFAULT_ALPHA, beta: float = VCD_DEFAULT_BETA) -> None:
        self.alpha = float(alpha)
        self.beta = float(beta)
        if not math.isfinite(self.alpha) or self.alpha < 0.0:
            raise ValueError("alpha must be a finite non-negative number")
        if not math.isfinite(self.beta) or not 0.0 <= self.beta <= 1.0:
            raise ValueError("beta must be a finite number within [0, 1]")

    def __call__(self, orig_logits: Any, noisy_logits: Any) -> Any:
        import torch

        orig = orig_logits.float()
        noisy = noisy_logits.float()
        log_probs_orig = torch.log_softmax(orig, dim=-1)
        if self.beta == 0.0:
            cutoff = log_probs_orig.max(dim=-1, keepdim=True).values * 0.0 + float("-inf")
        else:
            cutoff = math.log(self.beta) + log_probs_orig.max(dim=-1, keepdim=True).values
        plausible = log_probs_orig >= cutoff
        blended = (1.0 + self.alpha) * orig - self.alpha * noisy
        return torch.where(plausible, blended, torch.full_like(blended, float("-inf")))


def vcd_one_step_shared(
    orig_logits: Any,
    noisy_logits: Any,
    alpha: float = VCD_DEFAULT_ALPHA,
    beta: float | None = None,
) -> Any:
    """One-step *unclipped* VCD blend (Stage 3 Fast Engine).

    Unlike :class:`VCDLogitsProcessor`, this intentionally does not mask
    low-probability plausible tokens.  It is used by the one-step fast path
    where only the first-token distribution is needed for Yes/No scoring, so
    both branches share the same prompt preparation and run a single decoding
    step.  ``beta`` is accepted for API parity with the VCD configuration and
    validated when provided, but the unclipped blend does not depend on it.
    """
    alpha_value = float(alpha)
    if not math.isfinite(alpha_value) or alpha_value < 0.0:
        raise ValueError("alpha must be a finite non-negative number")
    if beta is not None:
        beta_value = float(beta)
        if not math.isfinite(beta_value) or not 0.0 <= beta_value <= 1.0:
            raise ValueError("beta must be a finite number within [0, 1]")
    if tuple(orig_logits.shape) != tuple(noisy_logits.shape):
        raise ValueError(
            "orig_logits and noisy_logits must have the same shape: "
            f"{tuple(orig_logits.shape)} != {tuple(noisy_logits.shape)}"
        )
    orig = orig_logits.float()
    noisy = noisy_logits.float()
    return (1.0 + alpha_value) * orig - alpha_value * noisy
