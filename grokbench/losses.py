"""Loss functions: cross-entropy at a chosen precision, StableMax CE
(Prieto et al., 2025) and MSE (Omnigrok MNIST / QM9 setting)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

DTYPES = {16: torch.float16, 32: torch.float32, 64: torch.float64}


def cross_entropy(logits, y, precision: int = 32):
    return F.cross_entropy(logits.to(DTYPES[precision]), y.long()).float()


def _s(x, eps: float = 1e-30):
    return torch.where(x < 0, 1.0 / (1.0 - x + eps), x + 1.0)


def stablemax_cross_entropy(logits, y):
    s = _s(logits.double())
    logp = torch.log(s / s.sum(-1, keepdim=True))
    return -logp.gather(-1, y.long()[:, None]).mean().float()


def mse_classification(out, y, num_classes: int):
    return F.mse_loss(out, F.one_hot(y.long(), num_classes).to(out.dtype))


def make_loss(name: str, kind: str, num_classes: int, precision: int = 32):
    if kind == "regression":
        if name not in ("mse", "auto"):
            raise ValueError("regression tasks use --loss mse")
        return lambda out, y: F.mse_loss(out.reshape(-1), y.reshape(-1))
    if name in ("ce", "auto"):
        return lambda out, y: cross_entropy(out, y, precision)
    if name == "stablemax":
        return stablemax_cross_entropy
    if name == "mse":
        return lambda out, y: mse_classification(out, y, out.shape[-1])
    raise ValueError(f"Unknown loss {name}")
