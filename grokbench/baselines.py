"""Baseline methods. Each method is a small class with the hooks of `Method`, called by train.py:

    loss.backward()
    info = method.before_step(step, batch)    # change gradients or the optimizer weight decay
    optimizer.step()
    info |= method.after_step(step)            # change the weights after the step
    method.on_eval(step, row)                  # after each evaluation (PNG-WD uses it for s2)

Methods (name of --method in brackets):
    Plain          [none]      constant weight decay --wd
    GrokfastMA     [ma]        Lee et al. (2024): g + lamb * mean of the last `window` gradients
    GrokfastEMA    [ema]       Lee et al. (2024): g + lamb * EMA(g, alpha)
    CriticalWindow [window]    Ali (2026): weight decay only for start <= t < start + length
    CvAdamW        [cvadamw]   Pandev (2026): weight decay driven by the change of a logit variance
    CPR            [cpr]       Franke et al. (2024): upper bound on 1/2 ||W||^2 per matrix
    NormProjection [normproj]  Omnigrok (Liu et al., 2023): ||theta|| kept at a fixed value
⊥Grad (Prieto et al., 2025) is the gradient transform `orthogonalize_grads`, usable with any method.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import torch
import torch.nn as nn

from .metrics import norm_tensor


class Batch:
    """What a method may read from the current training batch (accuracy computed only when asked)."""

    def __init__(self, out, y, loss: float, classification: bool):
        self.out, self.y, self.loss, self.classification = out, y, loss, classification
        self._acc = None

    @property
    def acc(self):
        """Batch accuracy (%) for classification, None for regression."""
        if self.classification and self._acc is None:
            self._acc = float((self.out.argmax(-1) == self.y).float().mean() * 100)
        return self._acc


class Method:
    """Default hooks: constant weight decay, no other change."""
    exclude_embeddings = False   # True: token/position embeddings never decay

    def __init__(self, wd: float = 0.0):
        self.wd = wd

    def setup(self, model, optimizer):
        self.model, self.opt = model, optimizer

    def lr_scale(self, step: int) -> float:
        return 1.0

    def before_step(self, step: int, batch: Batch) -> dict:
        return {"phase": 0, "weight_decay": self.wd}

    def after_step(self, step: int) -> dict:
        return {}

    def on_eval(self, step: int, row: dict):
        pass

    def summary(self) -> dict:
        return {}


Plain = Method


# helpers shared by several methods
def embedding_ids(model) -> set:
    return {id(p) for m in model.modules() if isinstance(m, nn.Embedding) for p in m.parameters()}


def param_groups(model, exclude_embeddings: bool):
    """One optimizer group that decays; embeddings in a second group with decay off if excluded."""
    emb = embedding_ids(model) if exclude_embeddings else set()
    decay = [p for p in model.parameters() if id(p) not in emb]
    keep = [p for p in model.parameters() if id(p) in emb]
    groups = [{"params": decay, "decay": True}]
    if keep:
        groups.append({"params": keep, "decay": False, "weight_decay": 0.0})
    return groups


def set_weight_decay(optimizer, wd: float):
    for g in optimizer.param_groups:
        g["weight_decay"] = wd if g.get("decay", True) else 0.0


@torch.no_grad()
def orthogonalize_grads(model):
    """⊥Grad: remove the gradient component parallel to the weights (per tensor), keep its norm."""
    for p in model.parameters():
        if p.grad is None:
            continue
        w, g = p.reshape(-1), p.grad.reshape(-1)
        g_orth = g - torch.dot(w, g) / (torch.dot(w, w) + 1e-30) * w
        g_orth.mul_(g.norm() / (g_orth.norm() + 1e-30))
        p.grad.copy_(g_orth.view_as(p.grad))


# Grokfast (same arithmetic as the reference code github.com/ironjr/grokfast)
def gradfilter_ma(model, grads, window_size=100, lamb=5.0):
    if grads is None:
        grads = {n: deque(maxlen=window_size) for n, p in model.named_parameters() if p.grad is not None}
    for n, p in model.named_parameters():
        if p.grad is not None:
            grads[n].append(p.grad.detach().clone())
            if len(grads[n]) == window_size:
                p.grad.add_(sum(grads[n]) / len(grads[n]), alpha=lamb)
    return grads


def gradfilter_ema(model, grads, alpha=0.98, lamb=2.0):
    if grads is None:
        grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    for n, p in model.named_parameters():
        if p.grad is not None:
            grads[n].mul_(alpha).add_(p.grad.detach(), alpha=1 - alpha)
            p.grad.add_(grads[n], alpha=lamb)
    return grads


class GrokfastMA(Method):
    def __init__(self, wd, window, lamb):
        super().__init__(wd)
        self.window, self.lamb, self.state = window, lamb, None

    def before_step(self, step, batch):
        self.state = gradfilter_ma(self.model, self.state, self.window, self.lamb)
        return {"phase": 0, "weight_decay": self.wd}


class GrokfastEMA(Method):
    def __init__(self, wd, alpha, lamb):
        super().__init__(wd)
        self.alpha, self.lamb, self.state = alpha, lamb, None

    def before_step(self, step, batch):
        self.state = gradfilter_ema(self.model, self.state, self.alpha, self.lamb)
        return {"phase": 0, "weight_decay": self.wd}


# Critical Windows (Ali, arXiv:2605.04396): decoupled decay inside one window, embeddings excluded
class CriticalWindow(Method):
    def __init__(self, wd, start, length, decay_embeddings=False):
        super().__init__(wd)
        self.lam, self.start, self.length = wd, start, length
        self.exclude_embeddings = not decay_embeddings
        self.wd = self.weight_decay(1)

    def weight_decay(self, step):
        return self.lam if self.start <= step < self.start + self.length else 0.0

    def before_step(self, step, batch):
        self.wd = self.weight_decay(step)
        set_weight_decay(self.opt, self.wd)
        return {"phase": int(self.wd > 0), "weight_decay": self.wd}


# CvAdamW (Pandev, arXiv:2607.20552)
#   C_v = Var(QK^T / sqrt(d_k)) measured once per epoch (output-logit variance for models without attention)
#   kappa form:   mu_t = a mu_{t-1} + (1 - a)(C_v(t) - C_v(t-1)),  lambda = base + kappa max(0, mu_t - tau)
#   z-score form: Z_t of the change, running mean/variance,        lambda = base + max(0, Z_t - z)
#   The adaptive term is off until the memorisation gate opens (train accuracy >= 99 %).
class AttentionLogitProbe:
    """Records Var(QK^T / sqrt(d_k)) of every nn.MultiheadAttention (causal positions) when enabled."""

    def __init__(self, model):
        self.mhas = [m for m in model.modules() if isinstance(m, nn.MultiheadAttention)]
        self.enabled, self.values = False, []
        self.handles = [m.register_forward_pre_hook(self._hook, with_kwargs=True) for m in self.mhas]

    @property
    def available(self):
        return len(self.mhas) > 0

    @torch.no_grad()
    def _hook(self, mod, args, kwargs):
        if not self.enabled:
            return
        x = args[0] if args else kwargs["query"]
        if not mod.batch_first:
            x = x.transpose(0, 1)
        B, T, E = x.shape
        H, dk = mod.num_heads, E // mod.num_heads
        w, b = mod.in_proj_weight, mod.in_proj_bias
        q = nn.functional.linear(x, w[:E], None if b is None else b[:E]).view(B, T, H, dk).transpose(1, 2)
        k = nn.functional.linear(x, w[E:2 * E], None if b is None else b[E:2 * E]).view(B, T, H, dk).transpose(1, 2)
        logits = (q @ k.transpose(-1, -2)) / math.sqrt(dk)
        causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        self.values.append(float(logits[..., causal].double().var()))

    def pop(self):
        if not self.values:
            return None
        v = sum(self.values) / len(self.values)
        self.values = []
        return v

    def remove(self):
        for h in self.handles:
            h.remove()


@dataclass
class CvWeightDecay:
    """The weight-decay rule of CvAdamW (Eq. 4-10), fed with one C_v value per measurement."""
    mode: str = "kappa"          # kappa | zscore
    base: float = 0.1
    kappa: float = 5.0
    tau: float = 0.0
    alpha: float = 0.9
    beta_z: float = 0.9
    z_thresh: float = 2.0
    eps: float = 1e-8
    cold_start: bool = True      # zscore: statistics start when the gate opens
    wd_max: float | None = None  # cap on lambda (not in the paper; None = no cap)

    def __post_init__(self):
        self.prev, self.mu, self.var, self.n, self.wd = None, 0.0, 0.0, 0, self.base

    def update(self, cv: float, gate_open: bool) -> float:
        if self.prev is None:
            self.prev = cv
            return self.wd
        v, self.prev = cv - self.prev, cv
        if self.mode == "kappa":
            self.mu = self.alpha * self.mu + (1 - self.alpha) * v
            adaptive = self.kappa * max(0.0, self.mu - self.tau)
        else:
            if self.cold_start and not gate_open:
                return self.wd
            if self.n == 0:
                self.mu, self.var = v, 0.0
            else:
                mu_old = self.mu
                self.mu = self.beta_z * self.mu + (1 - self.beta_z) * v
                self.var = self.beta_z * self.var + (1 - self.beta_z) * (v - mu_old) * (v - self.mu)
            self.n += 1
            adaptive = max(0.0, (v - self.mu) / math.sqrt(max(self.var, 0.0) + self.eps) - self.z_thresh)
        self.wd = self.base + (adaptive if gate_open else 0.0)
        if self.wd_max is not None:
            self.wd = min(self.wd, self.wd_max)
        return self.wd


class CvAdamW(Method):
    def __init__(self, rule: CvWeightDecay, every: int, gate_acc: float, gate_loss: float, signal: str = "auto"):
        super().__init__(rule.base)
        self.rule, self.every, self.gate_acc, self.gate_loss, self.signal = rule, every, gate_acc, gate_loss, signal
        self.gate, self.ema, self.last_cv, self.probe = False, None, float("nan"), None

    def setup(self, model, optimizer):
        super().setup(model, optimizer)
        if self.signal in ("auto", "attn"):
            self.probe = AttentionLogitProbe(model)
            if not self.probe.available:
                if self.signal == "attn":
                    raise ValueError("--cv_signal attn needs a model with attention")
                self.probe.remove()
                self.probe = None
        self.signal_used = "attn" if self.probe else "logits"

    def measure_next(self, step):
        """Switch the attention probe on for the forward pass of a measurement step."""
        if self.probe:
            self.probe.enabled = step % self.every == 0

    def before_step(self, step, batch):
        # memorisation gate on the running batch accuracy (or batch loss for regression)
        x = batch.acc if batch.acc is not None else batch.loss
        self.ema = x if self.ema is None else 0.9 * self.ema + 0.1 * x
        self.gate = self.gate or (self.ema >= self.gate_acc if batch.acc is not None else self.ema <= self.gate_loss)
        if step % self.every == 0:
            cv = self.probe.pop() if self.probe else float(batch.out.detach().double().var())
            if cv is not None:
                self.last_cv = cv
                self.rule.update(cv, self.gate)
        self.wd = self.rule.wd
        set_weight_decay(self.opt, self.wd)
        return {"phase": int(self.gate), "weight_decay": self.wd, "cv": self.last_cv}

    def summary(self):
        return {"cv_signal": self.signal_used}


# CPR (Franke et al., NeurIPS 2024, arXiv:2311.09058, Algorithm 1), mu = 1
#   lambda_j <- max(0, lambda_j + mu (R(W_j) - kappa_j)),  W_j <- (1 - lambda_j) W_j  after the step
#   R = 1/2 ||W||^2 on matrices (ndim >= 2) except embeddings; the optimizer has no weight decay.
#   kappa: "ws" = R at step cpr_ws (no constraint before), "init" = k R at step 0,
#          "standard" = k R at step 0 / init_scale^2 (bound of a standard initialisation).
class CPR(Method):
    def __init__(self, model, kappa="ws", k=1.0, ws_steps=1000, mu=1.0, init_scale=1.0):
        super().__init__(0.0)
        emb = embedding_ids(model)
        self.params = [p for p in model.parameters() if p.ndim >= 2 and id(p) not in emb]
        self.mode, self.k, self.ws, self.mu = kappa, k, ws_steps, mu
        self.lam = [0.0] * len(self.params)
        self.kappa = None
        if kappa in ("init", "standard"):
            scale = 1.0 if kappa == "init" else init_scale ** 2
            self.kappa = [k * self.reg(p) / scale for p in self.params]

    @staticmethod
    def reg(p):
        return 0.5 * float(p.detach().double().pow(2).sum())

    @torch.no_grad()
    def after_step(self, step):
        if self.kappa is None:
            if step < self.ws:
                return {"cpr_lambda": 0.0}
            self.kappa = [self.reg(p) for p in self.params]
        for j, p in enumerate(self.params):
            self.lam[j] = max(0.0, self.lam[j] + self.mu * (self.reg(p) - self.kappa[j]))
            if self.lam[j] > 0:
                p.mul_(max(0.0, 1.0 - self.lam[j]))      # clip at 0 (not specified in the paper)
        return {"cpr_lambda": sum(self.lam) / max(len(self.lam), 1)}


# Constrained norm (Omnigrok): train on the sphere ||theta|| = target
class NormProjection(Method):
    def __init__(self, wd, target):
        super().__init__(wd)
        self.target = target

    @torch.no_grad()
    def project(self):
        params = list(self.model.parameters())
        scale = self.target / norm_tensor(params).clamp_min(1e-30)
        for p in params:
            p.mul_(scale)

    def setup(self, model, optimizer):
        super().setup(model, optimizer)
        self.project()

    def after_step(self, step):
        self.project()
        return {}
