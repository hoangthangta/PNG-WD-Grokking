"""Train one model with one method; writes config.json, metrics.csv and summary.json into one folder.

    python -m grokbench.train --task algo --op mul --method ema --alpha 0.98 --lamb 2.0 --wd 0.005
    python -m grokbench.train --task mnist --method png_wd --auto_s1 train_acc --p1_wd 0.01 --p2_wd 0.01 \
                              --wd_norm 8 --norm_if_large

TASK_DEFAULTS  settings of the original Grokfast scripts
parse_args     command-line flags, grouped by topic
build_method   --method -> object from baselines.py or pngwd.py
run            training loop: step, method hooks, evaluation, logging
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch

from . import baselines as B
from .data import GraphTask, Sampler, build_task, collate_graphs
from .losses import make_loss
from .metrics import grad_stats, weight_norm
from .models import build_model
from .pngwd import PNGWD, AutoDecay, Phase, Turning

TASK_DEFAULTS = {
    # Grokfast main.py: 2-layer decoder, Adam(lr 1e-3, beta2 0.98), batch 512, 50 % train split
    "algo": dict(steps=100_000, batch_size=512, lr=1e-3, optimizer="adam", beta2=0.98, wd=0.0, loss="ce",
                 train_frac=0.5, warmup_steps=10),
    "algo_onehot": dict(steps=20_000, batch_size=0, lr=1e-3, optimizer="adamw", beta2=0.98, wd=0.0, loss="ce",
                        train_frac=0.4, warmup_steps=10),
    "sparse_parity": dict(steps=20_000, batch_size=0, lr=1e-3, optimizer="adamw", beta2=0.98, wd=0.0, loss="ce",
                          train_frac=0.5, warmup_steps=10),
    # Grokfast main_mnist.py (Omnigrok): 1,000 images, MLP 784-200-200-10, MSE, init x8, AdamW(1e-3, wd 0.01)
    "mnist": dict(steps=100_000, batch_size=200, lr=1e-3, optimizer="adamw", beta2=0.999, wd=0.01, loss="mse",
                  init_scale=8.0, warmup_steps=0),
    # Grokfast main_qm9.py (Omnigrok): 100 molecules, NNConv, MSE, init x3, AdamW(1e-3, wd 0), batch 32
    "qm9": dict(steps=100_000, batch_size=32, lr=1e-3, optimizer="adamw", beta2=0.999, wd=0.0, loss="mse",
                init_scale=3.0, warmup_steps=0),
}
METHODS = ["none", "ma", "ema", "window", "cvadamw", "cpr", "normproj", "png_wd"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Grokking experiments: PNG-WD and baselines")
    a = ap.add_argument

    # task and data
    a("--task", default="algo", choices=list(TASK_DEFAULTS))
    a("--op", default="mul", help="add|sub|mul|div|x2y2|x3xy")
    a("--p", type=int, default=97)
    a("--train_frac", type=float, default=None)
    a("--parity_k", type=int, default=3)
    a("--parity_noise", type=int, default=40)
    a("--parity_samples", type=int, default=2000)
    a("--n_train", type=int, default=None, help="MNIST/QM9 training subset size")
    a("--n_val", type=int, default=None)
    a("--qm9_target", type=int, default=None)
    a("--qm9_npz", default=None, help="DimeNet qm9_eV.npz (instead of torch_geometric)")
    a("--qm9_protocol", default="grokfast", choices=["grokfast", "subset"])
    a("--qm9_size", type=int, default=100)
    a("--qm9_pool", default="add", choices=["add", "mean"])
    a("--qm9_norm", default="none", choices=["none", "std"], help="std: standardise the target")
    a("--mnist_subset", default="first", choices=["first", "random"])
    a("--data_root", default="./data")
    a("--data_seed", type=int, default=0)
    a("--synthetic", action="store_true", help="random stand-in for MNIST/QM9 (offline tests)")

    # model
    a("--arch", default="auto", help="auto|transformer|mlp|nnconv|gcn")
    a("--dim", type=int, default=128)
    a("--num_layers", type=int, default=2)
    a("--num_heads", type=int, default=4)
    a("--dropout", type=float, default=0.0)
    a("--hidden", type=int, nargs="+", default=[200, 200])
    a("--no_bias", action="store_true")
    a("--gnn_hidden", type=int, default=64)
    a("--gnn_layers", type=int, default=2)
    a("--init_scale", type=float, default=None, help="multiply the initial weights (Omnigrok)")
    a("--precision", type=int, default=32, choices=[32, 64])

    # optimisation (None = task default)
    a("--steps", type=int, default=None)
    a("--batch_size", type=int, default=None, help="<= 0: full batch")
    a("--optimizer", default=None, choices=["adam", "adamw", "sgd"])
    a("--lr", type=float, default=None)
    a("--beta1", type=float, default=0.9)
    a("--beta2", type=float, default=None)
    a("--eps", type=float, default=1e-8)
    a("--momentum", type=float, default=0.9)
    a("--wd", type=float, default=None, help="weight decay (Critical Windows: inside the window; CvAdamW: base)")
    a("--warmup_steps", type=int, default=None)
    a("--loss", default=None, choices=["ce", "stablemax", "mse"])
    a("--ce_precision", type=int, default=32, choices=[16, 32, 64])
    a("--orthograd", action="store_true", help="⊥Grad gradient transform (with any method)")
    a("--grad_clip", type=float, default=0.0)

    # method and shared method parameters
    a("--method", "--filter", dest="method", default="none", choices=METHODS)
    a("--alpha", type=float, default=0.98, help="Grokfast-EMA smoothing")
    a("--lamb", type=float, default=2.0, help="Grokfast amplifier")
    a("--window", type=int, default=100, help="Grokfast-MA window")
    a("--gate_acc", type=float, default=99.0, help="memorisation gate: train acc (%%) (PNG-WD s1, CvAdamW)")
    a("--gate_r2", type=float, default=None, help="regression gate: train MSE <= (1 - gate_r2) Var(y)")
    a("--gate_loss", type=float, default=0.05, help="regression gate on the running train loss")

    # PNG-WD: phases (k = 1, 2, 3)
    for k in (1, 2, 3):
        a(f"--p{k}_wd", default="0", help=f"phase {k} weight decay: start[,end]")
        a(f"--p{k}_shape", default="const", choices=["const", "linear", "exp", "cosine"])
        a(f"--p{k}_lr_scale", type=float, default=1.0)
        a(f"--p{k}_ema", action="store_true", help="ablation: gradient EMA in this phase")
        a(f"--p{k}_alpha", type=float, default=0.98)
        a(f"--p{k}_lamb", type=float, default=2.0)
    a("--p2_len", type=int, default=None, help="length of the phase-2 schedule (default 1000 when s2 is online)")
    a("--wd_mode", default="decoupled", choices=["decoupled", "coupled"])
    # PNG-WD: turning steps
    a("--auto_s1", default="none", choices=["none", "train_acc", "train_loss"])
    a("--s1", type=int, default=0, help="fixed s1 (when --auto_s1 none)")
    a("--s1_min_step", type=int, default=0, help="s1 is not detected before this step")
    a("--s1_beta", type=float, default=0.9, help="smoothing of the running train acc / loss used for s1")
    a("--p2_auto", action="store_true", help="find the Comprehension decay online, from the first --p2_wd value")
    a("--auto_factor", type=float, default=1.2, help="p2_auto: multiply the decay by this ...")
    a("--auto_every", type=int, default=50, help="p2_auto: ... every this many steps")
    a("--auto_ratio", type=float, default=2.0, help="p2_auto: hold once the train loss exceeds ratio x its minimum")
    a("--auto_cap", type=float, default=100.0, help="p2_auto: upper limit, as a multiple of the start value")
    a("--auto_s2", default="none", choices=["none", "val_acc", "val_loss"])
    a("--s2", type=int, default=None, help="fixed s2 (when --auto_s2 none); default: no phase 3")
    a("--s2_acc", type=float, default=None, help="val acc of the s2 gate; default --threshold")
    a("--s2_loss", type=float, default=None, help="val loss of the s2 gate; default --loss_threshold")
    a("--s2_hold", type=int, default=0, help="steps the s2 condition must hold")
    a("--s2_min_gap", type=int, default=0, help="s2 not earlier than s1 + this")
    # PNG-WD: norm gate
    a("--wd_norm", type=float, default=0.0, help="lambda_norm (0 = gate off)")
    a("--norm_power", type=float, default=2.0)
    a("--norm_c", type=float, default=1.0, help="rho = c * rho_ref (also the normproj radius)")
    a("--norm_ref", default="standard_init", choices=["standard_init", "fresh_init", "at_s1"],
      help="rho_ref: initial norm / init_scale | norm of a new default init | norm at s1")
    a("--norm_mode", default="shrink", choices=["shrink", "wd"])
    a("--norm_if_large", action=argparse.BooleanOptionalAction, default=False,
      help="gate only if the initial norm exceeds rho (--no-norm_if_large: always)")

    # CvAdamW (Pandev, 2026)
    a("--cv_mode", default="kappa", choices=["kappa", "zscore"])
    a("--cv_kappa", type=float, default=5.0)
    a("--cv_tau", type=float, default=0.0)
    a("--cv_alpha", type=float, default=0.9)
    a("--cv_beta_z", type=float, default=0.9)
    a("--cv_z", type=float, default=2.0)
    a("--cv_no_cold_start", action="store_true")
    a("--cv_every", type=int, default=None, help="measurement period (default one epoch)")
    a("--cv_signal", default="auto", choices=["auto", "attn", "logits"])
    a("--cv_wd_max", type=float, default=None, help="cap on the weight decay (not in the paper)")
    # CPR (Franke et al., 2024)
    a("--cpr_kappa", default="ws", choices=["ws", "init", "standard"])
    a("--cpr_k", type=float, default=1.0)
    a("--cpr_ws", type=int, default=1000)
    a("--cpr_mu", type=float, default=1.0)
    # Critical Windows (Ali, 2026)
    a("--win_start", type=int, default=None)
    a("--win_len", type=int, default=None)
    a("--win_start_frac", type=float, default=0.1, help="used when --win_start is not set")
    a("--win_end_frac", type=float, default=0.6, help="used when --win_len is not set")
    a("--decay_embeddings", action="store_true")

    # evaluation and output
    a("--eval_every", type=int, default=100)
    a("--eval_dense_every", type=int, default=0, help="denser evaluation period at the start (0 = off)")
    a("--eval_dense_until", type=int, default=0, help="last step of the dense evaluation")
    a("--eval_batch", type=int, default=4096)
    a("--threshold", type=float, default=95.0, help="val acc (%%) counted as grokked")
    a("--loss_threshold", type=float, default=None, help="val loss counted as grokked (regression)")
    a("--stop_after", type=int, default=-1, help="stop this many steps after the threshold (-1: never)")
    a("--no_grad_metrics", action="store_true", help="skip gradient CV / Gini / top-10%% at evaluations")
    a("--out_dir", default="runs")
    a("--run_name", default=None)
    a("--seed", type=int, default=0)
    a("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    if args.wd is None:                      # method defaults that differ from the task default
        args.wd = {"cvadamw": 0.1, "window": 0.01}.get(args.method)
    for k, v in TASK_DEFAULTS[args.task].items():
        if getattr(args, k, None) is None:
            setattr(args, k, v)
    for k, v in dict(init_scale=1.0, warmup_steps=10).items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    if args.s2_acc is None:
        args.s2_acc = args.threshold
    if args.s2_loss is None:
        args.s2_loss = args.loss_threshold if args.loss_threshold is not None else 0.5
    return args


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def reference_norm(args, model, task):
    """rho_ref = norm of a standard (init_scale = 1) initialisation."""
    if args.norm_ref == "fresh_init":                        # build a default-initialised copy
        state = torch.get_rng_state()
        a2 = copy.copy(args); a2.init_scale = 1.0
        ref = weight_norm(build_model(a2, task))
        torch.set_rng_state(state)
        return ref
    return weight_norm(model) / args.init_scale              # every weight was multiplied by init_scale


def wd_values(text):
    v = [float(x) for x in str(text).split(",")]
    return v[0], (v[1] if len(v) > 1 else None)


def build_method(args, model, task):
    m = args.method
    if m == "none":
        return B.Plain(args.wd)
    if m == "ma":
        return B.GrokfastMA(args.wd, args.window, args.lamb)
    if m == "ema":
        return B.GrokfastEMA(args.wd, args.alpha, args.lamb)
    if m == "window":
        start = args.win_start if args.win_start is not None else int(args.win_start_frac * args.steps)
        length = args.win_len if args.win_len is not None else int(args.win_end_frac * args.steps) - start
        return B.CriticalWindow(args.wd, start, length, args.decay_embeddings)
    if m == "cvadamw":
        rule = B.CvWeightDecay(args.cv_mode, args.wd, args.cv_kappa, args.cv_tau, args.cv_alpha, args.cv_beta_z,
                               args.cv_z, cold_start=not args.cv_no_cold_start, wd_max=args.cv_wd_max)
        bs = task.n_train if args.batch_size <= 0 else min(args.batch_size, task.n_train)
        every = args.cv_every or max(1, math.ceil(task.n_train / bs))      # one epoch
        return B.CvAdamW(rule, every, args.gate_acc, args.gate_loss, args.cv_signal)
    if m == "cpr":
        return B.CPR(model, args.cpr_kappa, args.cpr_k, args.cpr_ws, args.cpr_mu, args.init_scale)
    if m == "normproj":
        return B.NormProjection(args.wd, args.norm_c * reference_norm(args, model, task))
    # png_wd
    phases = []
    for k in (1, 2, 3):
        start, end = wd_values(getattr(args, f"p{k}_wd"))
        phases.append(Phase(start, end, getattr(args, f"p{k}_shape"), getattr(args, f"p{k}_lr_scale"),
                            getattr(args, f"p{k}_ema"), getattr(args, f"p{k}_alpha"), getattr(args, f"p{k}_lamb")))
    turning = Turning(args.auto_s1, args.auto_s2, args.gate_acc, args.gate_loss, args.s1_min_step,
                      args.s2_acc, args.s2_loss, args.s2_hold, args.s2_min_gap, args.s1_beta)
    at_s1 = args.norm_ref == "at_s1"
    ref = None if at_s1 else args.norm_c * reference_norm(args, model, task)
    auto = AutoDecay(args.auto_factor, args.auto_every, args.auto_ratio, args.auto_cap) if args.p2_auto else None
    return PNGWD(phases, turning, args.steps, args.s1, args.s2, args.p2_len, args.wd_mode, args.wd_norm,
                 args.norm_power, args.norm_mode, args.norm_c, ref, at_s1, args.norm_if_large, auto)


def make_optimizer(model, args, method):
    groups = B.param_groups(model, method.exclude_embeddings)
    if args.optimizer == "adamw":
        return torch.optim.AdamW(groups, lr=args.lr, betas=(args.beta1, args.beta2), eps=args.eps,
                                 weight_decay=method.wd)
    if args.optimizer == "adam":          # weight decay of Adam is coupled L2
        return torch.optim.Adam(groups, lr=args.lr, betas=(args.beta1, args.beta2), eps=args.eps,
                                weight_decay=method.wd)
    return torch.optim.SGD(groups, lr=args.lr, momentum=args.momentum, weight_decay=method.wd)


# forward pass and evaluation
def forward_batch(model, task, idx, split, device, dtype):
    if isinstance(task, GraphTask):
        items = [(task.train if split == "train" else task.val)[i] for i in idx.tolist()]
        x, ei, b, y, ea = collate_graphs(items)
        return model(x.to(device, dtype), ei.to(device), b.to(device), ea.to(device, dtype)), y.to(device, dtype)
    X, Y = (task.x_train, task.y_train) if split == "train" else (task.x_val, task.y_val)
    x = X[idx].to(device)
    if not task.is_tokens:
        x = x.to(dtype)
    y = Y[idx].to(device)
    return model(x), (y.to(dtype) if task.kind == "regression" else y)


@torch.no_grad()
def evaluate(model, task, split, loss_fn, device, dtype, bs):
    model.eval()
    if split == "train":
        n = task.n_train
    else:
        n = len(task.val) if isinstance(task, GraphTask) else len(task.y_val)
    loss, correct = 0.0, 0
    for s in range(0, n, bs):
        idx = torch.arange(s, min(s + bs, n))
        out, y = forward_batch(model, task, idx, split, device, dtype)
        loss += float(loss_fn(out, y)) * len(idx)
        if task.kind == "classification":
            correct += int((out.argmax(-1) == y).sum())
    model.train()
    acc = 100.0 * correct / n if task.kind == "classification" else float("nan")
    return {f"{split}_loss": loss / n, f"{split}_acc": acc}


def is_eval_step(step, args):
    dense = args.eval_dense_every > 0 and step <= args.eval_dense_until
    return step == 1 or step == args.steps or step % (args.eval_dense_every if dense else args.eval_every) == 0


# training loop
def run(args) -> dict:
    set_seed(args.seed)
    device = torch.device(args.device)
    dtype = torch.float64 if args.precision == 64 else torch.float32
    task = build_task(args)
    model = build_model(args, task).to(device=device, dtype=dtype)
    loss_fn = make_loss(args.loss, task.kind, task.num_outputs, args.ce_precision)
    classification = task.kind == "classification"
    if args.gate_r2 is not None and not classification:       # gate_loss from the target variance
        ys = torch.cat([g[2] for g in task.train]) if isinstance(task, GraphTask) else task.y_train.float()
        args.gate_loss = float((1.0 - args.gate_r2) * ys.var())

    method = build_method(args, model, task)
    opt = make_optimizer(model, args, method)
    method.setup(model, opt)

    def lr_factor(s):                                          # linear warm-up x phase multiplier
        return min((s + 1) / max(args.warmup_steps, 1), 1.0) * method.lr_scale(s + 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    sampler = Sampler(task.n_train, args.batch_size, seed=args.seed)

    name = args.run_name or f"{task.name}_{args.method}_s{args.seed}"
    out = os.path.join(args.out_dir, name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.json"), "w", encoding="utf-8") as fh:
        json.dump(vars(args), fh, indent=2)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{name}] task={task.name} n_train={task.n_train} params={n_params} method={args.method} device={device}")

    csv_file = open(os.path.join(out, "metrics.csv"), "w", newline="", encoding="utf-8")
    writer, rows = None, []
    reached = reached_time = None
    train_time, t0 = 0.0, time.time()            # train_time: optimisation only (no evaluation, no logging)
    interrupted, step = False, 0
    try:
        for step in range(1, args.steps + 1):
            t_step = time.perf_counter()
            idx = sampler.next()
            if isinstance(method, B.CvAdamW):
                method.measure_next(step)
            out_b, y_b = forward_batch(model, task, idx, "train", device, dtype)
            loss = loss_fn(out_b, y_b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            loss_val = loss.item()

            log_now = is_eval_step(step, args)
            t_gs = time.perf_counter()
            gs = grad_stats(model) if log_now and not args.no_grad_metrics else {}
            t_gs = time.perf_counter() - t_gs                         # logging cost, not training time

            if args.orthograd:
                B.orthogonalize_grads(model)
            info = method.before_step(step, B.Batch(out_b.detach(), y_b, loss_val, classification))
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            sched.step()
            info.update(method.after_step(step))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            train_time += time.perf_counter() - t_step - t_gs

            if not math.isfinite(loss_val):
                print(f"step {step}: non-finite loss, stopping")
                break
            if not log_now:
                continue

            row = {"step": step, "batch_loss": loss_val, **{k: float(v) for k, v in info.items()},
                   "lr": opt.param_groups[0]["lr"], "weight_norm": weight_norm(model), **gs}
            row.update(evaluate(model, task, "train", loss_fn, device, dtype, args.eval_batch))
            row.update(evaluate(model, task, "val", loss_fn, device, dtype, args.eval_batch))
            row.update(time=time.time() - t0, train_time=train_time)
            rows.append(row)
            if writer is None:
                writer = csv.DictWriter(csv_file, fieldnames=list(row), extrasaction="ignore", restval="")
                writer.writeheader()
            writer.writerow(row)
            csv_file.flush()
            method.on_eval(step, row)

            if reached is None:
                hit = (row["val_acc"] >= args.threshold if classification else
                       args.loss_threshold is not None and row["val_loss"] <= args.loss_threshold)
                if hit:
                    reached, reached_time = step, train_time
            print(f"step {step:>7d} | train {row['train_loss']:.4f}/{row['train_acc']:.2f} "
                  f"| val {row['val_loss']:.4f}/{row['val_acc']:.2f} | wd {row['weight_decay']:.2e} "
                  f"| phase {row['phase']:.0f}", flush=True)
            if reached is not None and 0 <= args.stop_after <= step - reached:
                break
    except KeyboardInterrupt:
        interrupted = True
        print(f"interrupted at step {step}; keeping the {len(rows)} evaluations logged so far")
    csv_file.close()

    last = rows[-1] if rows else {}
    thr_key = f"steps_to_val_acc_{args.threshold:g}" if classification else f"steps_to_val_loss_{args.loss_threshold}"
    i_min = int(np.argmin([r["val_loss"] for r in rows])) if rows else None
    summary = {
        "run": name, "task": task.name, "method": args.method, "seed": args.seed,
        "steps_run": last.get("step", 0), thr_key: reached,
        "best_val_acc": max(r["val_acc"] for r in rows) if rows and classification else None,
        "final_val_acc": last.get("val_acc") if classification else None,
        "min_val_loss": rows[i_min]["val_loss"] if rows else None,
        "step_of_min_val_loss": rows[i_min]["step"] if rows else None,
        "final": last, "interrupted": interrupted, "n_params": n_params, "device": str(device),
        "wall_time_s": time.time() - t0, "train_time_s": train_time,
        "ms_per_step": 1000.0 * train_time / max(last.get("step", 1), 1),
        "train_time_to_threshold_s": reached_time,
        **method.summary(),
    }
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "final"}, indent=2))
    return summary


def main(argv=None):
    for s in (sys.stdout, sys.stderr):           # Windows consoles: print symbols such as ⊥ safely
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    run(parse_args(argv))


if __name__ == "__main__":
    main()
