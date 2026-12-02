"""PNG-WD: Phased Norm-Gated Weight Decay.

Phases     Warm-up [1, s1] -> Comprehension (s1, s2] -> Stabilization (s2, T], each with its own weight
           decay (constant or scheduled start -> end) and learning-rate multiplier. By default s2 = T.
s1         first step where the running train accuracy reaches gate_acc (regression: train loss <= gate_loss)
s2         optional: val accuracy >= s2_acc (val loss <= s2_loss) held for s2_hold steps
Norm gate  theta <- theta * (1 - lr * g),  g = lambda_norm * max(0, ||theta|| / rho - 1)^p,  rho = c * rho_ref
Auto decay optional: the Comprehension decay is raised until the train loss rises, then held (AutoDecay)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .baselines import Method, gradfilter_ema, set_weight_decay
from .metrics import norm_tensor


def schedule(step: int, length: int, start: float, end: float, shape: str) -> float:
    """Weight decay `step` steps into a schedule of `length` steps (exp: start + (end - start)(1 - e^{-5 r}))."""
    if shape == "const" or length <= 0:
        return start
    r = min(max(step / length, 0.0), 1.0)
    phi = {"linear": r, "exp": 1 - math.exp(-5 * r), "cosine": (1 - math.cos(math.pi * r)) / 2}[shape]
    return start + (end - start) * phi


@dataclass
class Phase:
    wd_start: float = 0.0
    wd_end: float | None = None      # None: constant wd_start
    shape: str = "const"             # const | linear | exp | cosine
    lr_scale: float = 1.0
    use_ema: bool = False            # ablation only
    alpha: float = 0.98
    lamb: float = 2.0

    def wd(self, step, length):
        if self.wd_end is None:
            return self.wd_start
        return schedule(step, length, self.wd_start, self.wd_end, self.shape)


@dataclass
class Turning:
    """Online turning steps. A mode "none" keeps the fixed step given to PNGWD."""
    s1_mode: str = "train_acc"       # none | train_acc | train_loss
    s2_mode: str = "val_acc"         # none | val_acc | val_loss
    gate_acc: float = 99.0
    gate_loss: float = 0.05
    s1_min_step: int = 0             # s1 is not detected before this step
    s2_acc: float = 95.0
    s2_loss: float = 0.5
    s2_hold: int = 0                 # the val condition must hold this many steps (and >= 2 evaluations)
    s2_min_gap: int = 0              # s2 is not detected before s1 + s2_min_gap
    s1_beta: float = 0.9             # smoothing of the running train acc / loss used for s1

    def __post_init__(self):
        self.s1 = self.s2 = None
        self.ema, self.since, self.hits = None, None, 0

    def on_batch(self, step, acc, loss) -> bool:
        """Every step. True when s1 fires."""
        if self.s1_mode == "none" or self.s1 is not None:
            return False
        x = acc if self.s1_mode == "train_acc" else loss
        self.ema = x if self.ema is None else self.s1_beta * self.ema + (1 - self.s1_beta) * x
        done = self.ema >= self.gate_acc if self.s1_mode == "train_acc" else self.ema <= self.gate_loss
        if done and step >= self.s1_min_step:
            self.s1 = step
            return True
        return False

    def on_eval(self, step, row, s1) -> bool:
        """After each evaluation. True when s2 fires. s1: the current first turning step (or None)."""
        if self.s2_mode == "none" or self.s2 is not None or s1 is None:
            return False
        ok = row["val_acc"] >= self.s2_acc if self.s2_mode == "val_acc" else row["val_loss"] <= self.s2_loss
        if not ok:
            self.since, self.hits = None, 0
            return False
        self.since = step if self.since is None else self.since
        self.hits += 1
        if self.hits >= 2 and step - self.since >= self.s2_hold and step >= s1 + self.s2_min_gap:
            self.s2 = step
            return True
        return False


@dataclass
class AutoDecay:
    """Comprehension decay found online: start at `start`, multiply by `factor` every `every` steps, and
    hold the value once the running train loss exceeds `ratio` x its lowest value since s1."""
    factor: float = 1.2
    every: int = 50
    ratio: float = 2.0
    cap: float = 100.0               # the decay never exceeds cap x start

    def __post_init__(self):
        self.value = self.loss = self.loss_min = self.first_step = None
        self.held_at = None

    def update(self, step, loss, start) -> float:
        if self.value is None:                                     # first Comprehension step
            self.value, self.first_step, self.loss = start, step, loss
            self.loss_min = loss
            return self.value
        self.loss = 0.9 * self.loss + 0.1 * loss
        self.loss_min = min(self.loss_min, self.loss)
        if self.held_at is None:
            if self.loss > self.ratio * self.loss_min:
                self.held_at = step
            elif (step - self.first_step) % self.every == 0:
                self.value = min(self.value * self.factor, start * self.cap)
        return self.value


class PNGWD(Method):
    def __init__(self, phases, turning: Turning, total_steps, s1=0, s2=None, p2_len=None, wd_mode="decoupled",
                 wd_norm=0.0, norm_power=2.0, norm_mode="shrink", norm_c=1.0, ref_norm=None, ref_at_s1=False,
                 norm_if_large=False, auto: AutoDecay | None = None):
        super().__init__(0.0)
        self.auto = auto                                           # None: fixed Comprehension schedule
        self.phases, self.turning, self.T = phases, turning, total_steps
        # online turning steps sit at T until they fire
        self.s1 = total_steps if turning.s1_mode != "none" else s1
        self.s2 = total_steps if turning.s2_mode != "none" else (s2 or total_steps)
        self.s1 = min(self.s1, self.s2)
        self.p2_len = p2_len or (1000 if turning.s2_mode != "none" else None)
        self.wd_mode, self.wd_norm, self.norm_power, self.norm_mode = wd_mode, wd_norm, norm_power, norm_mode
        # rho = c * rho_ref; with ref_at_s1, rho = c * ||theta|| at s1 (the gate is off before s1)
        self.norm_c, self.ref_norm, self.ref_at_s1, self.norm_if_large = norm_c, ref_norm, ref_at_s1, norm_if_large
        self.events, self.ema_state, self.last_phase = [], None, None

    def setup(self, model, optimizer):
        super().setup(model, optimizer)
        self.params = list(model.parameters())
        self.decay_params = [p for g in optimizer.param_groups if g.get("decay", True) for p in g["params"]]
        if self.ref_at_s1:
            self.ref_norm = None                                   # set when s1 fires
        if self.norm_if_large and self.ref_norm and float(norm_tensor(self.params)) <= self.ref_norm * 1.01:
            print("norm gate off: initial norm is not above the reference")
            self.wd_norm = 0.0

    # phases
    def phase(self, step):
        if self.s1 > 0 and step <= self.s1:
            return 1
        return 2 if step <= self.s2 else 3

    def lr_scale(self, step):
        return self.phases[self.phase(step) - 1].lr_scale

    def weight_decay(self, step):
        k = self.phase(step)
        if k == 1:
            return self.phases[0].wd(step, self.s1)
        if k == 2:
            if self.auto is not None:
                return self.auto.value
            return self.phases[1].wd(step - self.s1, self.p2_len or self.s2 - self.s1)
        return self.phases[2].wd(step - self.s2, self.T - self.s2)

    def set_s1(self, step):
        self.s1 = min(step, self.s2)
        self.events.append(["s1", step])
        if self.ref_at_s1:
            self.ref_norm = self.norm_c * float(norm_tensor(self.params))
        print(f"*** s1 = {step}")

    def set_s2(self, step):
        self.s2 = max(step, self.s1)
        self.events.append(["s2", step])
        print(f"*** s2 = {step}")

    # hooks
    @torch.no_grad()
    def before_step(self, step, batch):
        if self.turning.s1 is None and self.turning.s1_mode != "none":
            if self.turning.on_batch(step, batch.acc, batch.loss):
                self.set_s1(step)
        k = self.phase(step)
        spec = self.phases[k - 1]
        if k == 2 and self.auto is not None:
            held = self.auto.held_at
            self.auto.update(step, float(batch.loss), self.phases[1].wd_start)
            if held is None and self.auto.held_at is not None:
                self.events.append(["auto_wd", step, round(self.auto.value, 6)])
                print(f"*** decay held at {self.auto.value:.4g}")
        wd = self.weight_decay(step)

        # norm gate, with tensor arithmetic so that the loop does not wait for the GPU
        ratio = term = torch.tensor(float("nan"))
        if self.wd_norm > 0 and self.ref_norm:
            ratio = norm_tensor(self.params) / self.ref_norm
            term = self.wd_norm * torch.relu(ratio - 1) ** self.norm_power
            if self.norm_mode == "wd":
                wd = wd + float(term)                              # ablation: term added to the optimizer WD
            else:
                factor = (1 - self.opt.param_groups[0]["lr"] * term).clamp_min(0)
                for p in self.decay_params:
                    p.mul_(factor)

        # gradient EMA: ablation only, reset when an EMA phase starts
        if spec.use_ema:
            if self.last_phase != k:
                self.ema_state = None
            self.ema_state = gradfilter_ema(self.model, self.ema_state, spec.alpha, spec.lamb)
        self.last_phase = k

        if self.wd_mode == "decoupled":
            set_weight_decay(self.opt, wd)
        else:                                                      # coupled: L2 term added to the gradient
            set_weight_decay(self.opt, 0.0)
            for p in self.params:
                if p.grad is not None and wd:
                    p.grad.add_(p, alpha=wd)
        self.wd = wd
        return {"phase": k, "weight_decay": wd, "norm_ratio": ratio, "norm_term": term}

    def on_eval(self, step, row):
        s1 = self.s1 if (self.turning.s1_mode == "none" or self.turning.s1 is not None) else None
        if self.turning.on_eval(step, row, s1):
            self.set_s2(step)

    def summary(self):
        return {"turning_steps": {"s1": self.s1, "s2": self.s2, "auto_events": self.events},
                "auto_wd": self.auto.value if self.auto else None,
                "norm_ref_used": self.ref_norm}
