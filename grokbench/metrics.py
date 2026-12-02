"""Weight norm and gradient-inequality metrics (Gini, CV, top-10 % share)."""
from __future__ import annotations

import torch

EPS = 1e-12


def norm_tensor(params) -> torch.Tensor:
    """||theta|| of a list of parameters, as a 0-d tensor (no GPU -> CPU sync)."""
    return torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.detach()) for p in params]))


@torch.no_grad()
def weight_norm(model) -> float:
    return float(sum(p.detach().double().pow(2).sum() for p in model.parameters()).sqrt())


def gini(g: torch.Tensor) -> float:
    """sum_i (2i - n - 1) g_(i) / (n sum g), g sorted ascending."""
    g = torch.sort(g.reshape(-1).double()).values
    n = g.numel()
    i = torch.arange(1, n + 1, dtype=g.dtype, device=g.device)
    return float(((2 * i - n - 1) * g).sum() / (n * g.sum() + EPS))


def coef_variation(g: torch.Tensor) -> float:
    g = g.reshape(-1).double()
    return float(g.std(unbiased=False) / (g.mean() + EPS))


def topk_share(g: torch.Tensor, ratio: float = 0.1) -> float:
    g = g.reshape(-1).double()
    k = max(1, int(ratio * g.numel()))
    return float(torch.topk(g, k).values.sum() / (g.sum() + EPS))


def grad_stats(model) -> dict:
    gs = [p.grad.detach().reshape(-1) for p in model.parameters() if p.grad is not None]
    g = torch.cat(gs).abs().double() if gs else torch.zeros(1, dtype=torch.float64)
    return {"grad_norm": float(g.pow(2).sum().sqrt()), "grad_gini": gini(g),
            "grad_cv": coef_variation(g), "grad_top_share": topk_share(g)}
