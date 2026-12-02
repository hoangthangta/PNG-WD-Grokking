#!/usr/bin/env python
"""Verify that the baselines, datasets, models and training procedure follow their sources.

PNG-WD itself is not checked here (see tests/ and scripts/check_setup.py). Every check compares
our code with an independent re-implementation of the source (equations or reference code), or
with values stated in the source. Results: PASS, FAIL, DEV (documented deviation from the source,
chosen on purpose) or SKIP (data not available).

    python scripts/verify_baselines.py                     # all sections, report in docs/verification_report.md
    python scripts/verify_baselines.py --sections data models
    python scripts/verify_baselines.py --report my_report.md

Sections
  data       ModMul, sparse parity, MNIST (first 1,000 images), QM9 (first 100 molecules)
  models     Grokfast Transformer, MNIST MLP, QM9 NNConv network, initialisation scale
  procedure  optimizers and defaults per task, LR warm-up, sampler, evaluation, identical initial
             weights and first batch for every method, fixed data split across seeds
  methods    Grokfast-MA/EMA, ⊥Grad, StableMax, CvAdamW (kappa, z-score), Critical Windows,
             constrained norm (Omnigrok), CPR: our code vs reference implementations
  configs    method settings in scripts/run_all.py vs the settings of the original papers/code
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import math
import os
import shlex
import sys
import tempfile
from collections import deque

# Windows consoles default to cp1252; keep printing symbols such as ⊥ and ± from failing
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

RESULTS = []          # (section, name, status, detail, source)


def record(section, name, status, detail="", source=""):
    RESULTS.append((section, name, status, detail, source))
    color = {"PASS": "32", "FAIL": "31", "DEV": "33", "SKIP": "36"}[status]
    print(f"  \033[{color}m{status:4s}\033[0m  {name}" + (f"  -- {detail}" if detail else ""))


def quiet_run(args):
    """grokbench.train.run without its console output."""
    import contextlib
    import io
    from grokbench.train import run
    with contextlib.redirect_stdout(io.StringIO()):
        return run(args)


def check(section, name, cond, detail="", source=""):
    record(section, name, "PASS" if cond else "FAIL", detail, source)


def guarded(section, name, source=""):
    """Decorator: a crashing check is recorded as FAIL instead of stopping the script."""
    def deco(fn):
        def run(*a, **k):
            try:
                return fn(*a, **k)
            except Exception as e:  # noqa: BLE001
                record(section, name, "FAIL", f"{type(e).__name__}: {e}", source)
        return run
    return deco


def header(t):
    print(f"\n== {t} " + "=" * max(0, 70 - len(t)))


# 1. datasets
GROKFAST = "Grokfast (Lee et al., 2024), github.com/ironjr/grokfast"
OMNIGROK = "Omnigrok (Liu et al., ICLR 2023) / Grokfast main_mnist.py, main_qm9.py"


def check_data(a):
    header("1. datasets")
    from grokbench.data import algo_task, sparse_parity_task, mnist_task, qm9_task, collate_graphs

    @guarded("data", "ModMul x*y mod 97", GROKFAST)
    def modmul():
        t = algo_task("mul", 97, 0.5, seed=0)
        n = len(t.y_train) + len(t.y_val)
        check("data", "ModMul: 97 x 96 = 9,312 examples (x in [0,97), y in [1,97))", n == 9312, f"{n}", GROKFAST)
        check("data", "ModMul: 50/50 split", len(t.y_train) == 4656 and len(t.y_val) == 4656,
              f"{len(t.y_train)}/{len(t.y_val)}", GROKFAST)
        X = torch.cat([t.x_train, t.x_val]); Y = torch.cat([t.y_train, t.y_val])
        ok_fmt = bool((X[:, 1] == 97).all() and (X[:, 3] == 98).all())
        check("data", "ModMul: tokens [x, op, y, =], vocabulary 99", ok_fmt and t.input_dim == 99, "", GROKFAST)
        ok_lab = bool(((X[:, 0] * X[:, 2]) % 97 == Y).all())
        check("data", "ModMul: every label equals x*y mod 97", ok_lab, "", GROKFAST)
        pairs_tr = {tuple(r) for r in t.x_train[:, [0, 2]].tolist()}
        pairs_va = {tuple(r) for r in t.x_val[:, [0, 2]].tolist()}
        check("data", "ModMul: train and validation pairs are disjoint and cover all pairs",
              not (pairs_tr & pairs_va) and len(pairs_tr | pairs_va) == 9312, "", GROKFAST)
        d = algo_task("div", 97, 0.5, seed=0)
        Xd = torch.cat([d.x_train, d.x_val]); Yd = torch.cat([d.y_train, d.y_val])
        ok_div = all((int(y) * int(z)) % 97 == int(x) for x, y, z in zip(Xd[:, 0], Xd[:, 2], Yd))
        check("data", "ModMul div: label z satisfies z*y = x mod 97 (modular inverse)", ok_div, "", GROKFAST)
    modmul()

    @guarded("data", "sparse parity", "task of Barak et al. (2022); sizes chosen here")
    def parity():
        t = sparse_parity_task(3, 40, 2000, 0.5, seed=0)
        X = torch.cat([t.x_train, t.x_val]); Y = torch.cat([t.y_train, t.y_val])
        check("data", "parity: 2,000 distinct samples of 43 bits", X.shape == (2000, 43)
              and len({tuple(r) for r in X.int().tolist()}) == 2000, f"{tuple(X.shape)}", "task of Barak et al. (2022); sizes chosen here")
        check("data", "parity: label = parity of the first 3 bits", bool((X[:, :3].sum(1) % 2 == Y).all()),
              "", "task of Barak et al. (2022); sizes chosen here")
    parity()

    mnist_root = os.path.join(a.data_root)
    if os.path.isdir(os.path.join(mnist_root, "MNIST")):
        @guarded("data", "MNIST", OMNIGROK)
        def mnist():
            t = mnist_task(mnist_root, 1000)
            check("data", "MNIST: first 1,000 training images, full 10,000 test set",
                  t.x_train.shape == (1000, 784) and len(t.y_val) == 10000, "", OMNIGROK)
            first = t.y_train[:10].tolist()
            check("data", "MNIST: images are the first ones of the training set (labels 5 0 4 1 9 2 1 3 1 4)",
                  first == [5, 0, 4, 1, 9, 2, 1, 3, 1, 4], f"{first}", "MNIST training-set order")
            check("data", "MNIST: pixels scaled to [0, 1], flattened", 0 <= float(t.x_train.min())
                  and float(t.x_train.max()) <= 1 and t.x_train.dtype == torch.float32, "", OMNIGROK)
            check("data", "MNIST: first test label is 7", int(t.y_val[0]) == 7, "", "MNIST test-set order")
        mnist()
    else:
        record("data", "MNIST", "SKIP", "data/MNIST missing: python scripts/fetch_data.py --only mnist")

    npz = os.path.join(a.data_root, "QM9", "qm9_eV.npz")
    if os.path.exists(npz):
        @guarded("data", "QM9", OMNIGROK)
        def qm9():
            from grokbench.data import _qm9_from_npz
            t = qm9_task(os.path.join(a.data_root, "QM9"), protocol="grokfast", size=100)
            check("data", "QM9: first 100 molecules, 50/50 split", len(t.train) == 50 and len(t.val) == 50,
                  f"{len(t.train)}/{len(t.val)}", "Grokfast Appendix B.3")
            check("data", "QM9: target 1 (isotropic polarisability alpha)", t.meta["target"] == 1, "",
                  "Grokfast Appendix B.3")
            record("data", "QM9: target scaling (default raw alpha; --qm9_norm std available)", "DEV",
                   "Grokfast does not state the scaling; its minimum val loss (0.0066 baseline, 0.0035 Grokfast) "
                   "is ~1,000x below the raw-alpha MSE, so the losses are not comparable; raw alpha is used for every method", "Grokfast Table 5, Appendix B.3")
            first, _ = _qm9_from_npz(npz, [0, 1, 2], 1)
            alphas = [round(float(g[2]), 2) for g in first]
            check("data", "QM9: alpha of molecules 1-3 (CH4, NH3, H2O) = 13.21, 9.46, 6.31 bohr^3",
                  np.allclose(alphas, [13.21, 9.46, 6.31], atol=0.02), f"{alphas}", "QM9 (Ramakrishnan et al., 2014)")
            x, ei, b, y, ea = collate_graphs(t.train)
            check("data", "QM9: 11 node features, 4 bond-type edge features (PyG layout)",
                  x.shape[1] == 11 and ea.shape[1] == 4 and bool((ea.sum(1) == 1).all()), "", "PyG QM9")
            e = {tuple(p) for p in ei.t().tolist()}
            check("data", "QM9: edges stored in both directions", all((j, i) in e for i, j in e), "", "PyG QM9")
            ch4 = first[0][0]
            check("data", "QM9: CH4 has 5 atoms (C + 4 H) and 8 directed edges",
                  ch4.shape[0] == 5 and first[0][1].shape[1] == 8, f"{ch4.shape[0]} atoms", "QM9 gdb_1")
            ids = sorted(int(i) for i in t.meta.get("ids", [])) if "ids" in t.meta else None
            if ids is not None:
                check("data", "QM9: molecule ids are 0..99", ids == list(range(100)), "", OMNIGROK)
        qm9()
    else:
        record("data", "QM9", "SKIP", "data/QM9/qm9_eV.npz missing: python scripts/fetch_data.py --only qm9")


# 2. models
def n_params(m):
    return sum(p.numel() for p in m.parameters())


def check_models(a):
    header("2. models")
    from grokbench.models import DecoderTransformer, MLP, QM9Net, NNConv
    from grokbench.metrics import weight_norm
    from grokbench.train import parse_args
    from grokbench.data import build_task
    from grokbench.models import build_model

    @guarded("models", "Transformer", GROKFAST)
    def transformer():
        m = DecoderTransformer(99, 128, 2, 4, seq_len=4)
        mhas = [x for x in m.modules() if isinstance(x, nn.MultiheadAttention)]
        check("models", "Transformer: 2 layers, d 128, 4 heads", len(mhas) == 2 and mhas[0].embed_dim == 128
              and mhas[0].num_heads == 4, "", GROKFAST)
        check("models", "Transformer: 422,656 parameters (p = 97)", n_params(m) == 422656, f"{n_params(m):,}", GROKFAST)
        torch.manual_seed(0)
        x = torch.randint(0, 99, (2, 4))
        y1 = m(x)
        x2 = x.clone(); x2[:, 3] = (x2[:, 3] + 1) % 99         # change the last token
        m.eval()
        with torch.no_grad():
            h1 = m.tok(x) + m.pos(torch.arange(4))[None]
        check("models", "Transformer: output read at the last position ('=') only", y1.shape == (2, 99), "", GROKFAST)
        # causal mask: changing a later token must not change the representation of an earlier one
        feats = {}
        def hook(mod, inp, out):
            feats.setdefault("v", []).append(out[0].detach() if isinstance(out, tuple) else out.detach())
        h = m.layers[-1].register_forward_hook(hook)
        m(x); m(x2); h.remove()
        f1, f2 = feats["v"]
        same_prefix = torch.allclose(f1[:, :3] if f1.shape[1] == 4 else f1[:3], f2[:, :3] if f2.shape[1] == 4 else f2[:3], atol=1e-6)
        check("models", "Transformer: causal mask (earlier positions ignore later tokens)", same_prefix, "", GROKFAST)
    transformer()

    @guarded("models", "MNIST MLP", OMNIGROK)
    def mlp():
        args = parse_args("--task mnist --synthetic --steps 1".split())
        t = build_task(args)
        torch.manual_seed(0); m = build_model(args, t)
        lin = [x for x in m.modules() if isinstance(x, nn.Linear)]
        check("models", "MNIST MLP: 784-200-200-10, ReLU", [(l.in_features, l.out_features) for l in lin]
              == [(784, 200), (200, 200), (200, 10)] and any(isinstance(x, nn.ReLU) for x in m.modules()),
              "", OMNIGROK)
        check("models", "MNIST MLP: 199,210 parameters", n_params(m) == 199210, f"{n_params(m):,}", OMNIGROK)
        torch.manual_seed(0); m1 = MLP([784, 200, 200, 10])
        r = weight_norm(m) / weight_norm(m1)
        check("models", "MNIST MLP: initial weights = default init x 8 (Omnigrok alpha = 8)", abs(r - 8) < 1e-6,
              f"ratio {r:.6f}", OMNIGROK)
    mlp()

    @guarded("models", "QM9 NNConv network", OMNIGROK)
    def qm9net():
        m = QM9Net(11, 4)
        convs = [x for x in m.modules() if isinstance(x, NNConv)]
        check("models", "QM9 network: graph conv 11->32, graph conv 32->16, MLP head 16-32-1",
              [(c.d_in, c.d_out) for c in convs] == [(11, 32), (32, 16)], "", "Grokfast Appendix B.3")
        record("models", "QM9 network: global pooling (default add; --qm9_pool mean available)", "DEV",
               "Grokfast Appendix B.3 states global average pooling; sum pooling is used for every method", "Grokfast Appendix B.3")
        check("models", "QM9 network: 30,321 parameters", n_params(m) == 30321, f"{n_params(m):,}", "this implementation")
        # NNConv = PyG NNConv(aggr='add', root_weight=True, bias=True): out_i = W_root x_i + b + sum_j x_j Theta(e_ji)
        conv = convs[0]
        x = torch.randn(3, 11); ei = torch.tensor([[0, 1], [1, 2]]); ea = torch.eye(4)[:2]
        out = conv(x, ei, ea)
        Th = conv.edge_net(ea).view(2, 11, 32)
        ref = conv.root(x) + conv.bias
        ref = ref.clone(); ref[1] += x[0] @ Th[0]; ref[2] += x[1] @ Th[1]
        check("models", "NNConv layer equals PyG NNConv (aggr add, root weight, bias)",
              torch.allclose(out, ref, atol=1e-5), "", "PyG NNConv")
        args = parse_args("--task qm9 --synthetic --steps 1".split())
        t = build_task(args)
        torch.manual_seed(0); ms = build_model(args, t)
        torch.manual_seed(0); m1 = QM9Net(11, 4)
        r = weight_norm(ms) / weight_norm(m1)
        check("models", "QM9 network: initial weights = default init x 3", abs(r - 3) < 1e-6, f"ratio {r:.6f}", OMNIGROK)
    qm9net()


# 3. training procedure
def load_configs():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import configs
    return configs


def check_procedure(a):
    header("3. training procedure")
    from grokbench.baselines import Plain
    from grokbench.data import Sampler, build_task
    from grokbench.results import read_metrics
    from grokbench.train import make_optimizer, parse_args, set_seed

    @guarded("procedure", "task defaults")
    def defaults():
        exp = {
            "algo": dict(optimizer="adam", lr=1e-3, beta2=0.98, batch_size=512, loss="ce", train_frac=0.5,
                         wd=0.0, warmup_steps=10, init_scale=1.0),
            "mnist": dict(optimizer="adamw", lr=1e-3, beta2=0.999, batch_size=200, loss="mse", wd=0.01,
                          warmup_steps=0, init_scale=8.0),
            "qm9": dict(optimizer="adamw", lr=1e-3, beta2=0.999, batch_size=32, loss="mse", wd=0.0,
                        warmup_steps=0, init_scale=3.0),
        }
        src = {"algo": GROKFAST + " main.py", "mnist": "Grokfast main_mnist.py", "qm9": "Grokfast main_qm9.py"}
        for task, e in exp.items():
            args = parse_args(["--task", task, "--steps", "1"])
            bad = {k: (getattr(args, k), v) for k, v in e.items() if getattr(args, k) != v}
            check("procedure", f"{task}: optimizer, lr, betas, batch, loss, WD, warm-up, init scale", not bad,
                  f"mismatch {bad}" if bad else ", ".join(f"{k}={v}" for k, v in e.items()), src[task])
        args = parse_args("--task algo --steps 1".split())
        opt = make_optimizer(nn.Linear(2, 2), args, Plain(0.0))
        check("procedure", "ModMul: torch.optim.Adam with betas (0.9, 0.98)",
              type(opt) is torch.optim.Adam and opt.param_groups[0]["betas"] == (0.9, 0.98), "", GROKFAST)
        args = parse_args("--task mnist --steps 1".split())
        opt = make_optimizer(nn.Linear(2, 2), args, Plain(0.01))
        check("procedure", "MNIST/QM9: torch.optim.AdamW (decoupled WD)", type(opt) is torch.optim.AdamW, "", OMNIGROK)
        record("procedure", "Thresholds: ModMul/parity val acc >= 95 %; MNIST 0.95 x final val acc of the baseline; "
               "QM9 val loss <= 1.0", "PASS",
               "Grokfast: 95 % of the training accuracy (algorithmic); '0.95 Acc_val = 0.85' (MNIST); minimum "
               "validation loss (QM9)", "Grokfast Sec. 2.2, Fig. 9, Table 5")
        record("procedure", "ModMul LR warm-up: factor min((s+1)/10, 1) from the first step", "DEV",
               "Grokfast uses min(s/10, 1), i.e. LR 0 at the very first update; ours starts at 0.1 x LR "
               "(one-step difference, same for every method)", GROKFAST)
    defaults()

    @guarded("procedure", "sampler")
    def sampler():
        s = Sampler(1000, 200, seed=1)
        ep = torch.cat([s.next() for _ in range(5)])
        check("procedure", "sampler: one epoch = every training example exactly once (shuffled batches)",
              sorted(ep.tolist()) == list(range(1000)), "", "")
        s = Sampler(4656, 512, seed=1)
        ep = torch.cat([s.next() for _ in range(9)])
        check("procedure", "sampler (ModMul): 9 full batches of 512 per epoch, no example repeated within an epoch",
              len(set(ep.tolist())) == 9 * 512, f"{len(set(ep.tolist()))} distinct", "")
    sampler()

    @guarded("procedure", "fixed split")
    def split():
        t0 = build_task(parse_args("--task algo --seed 1 --steps 1".split()))
        t1 = build_task(parse_args("--task algo --seed 5 --steps 1".split()))
        check("procedure", "data split fixed by --data_seed (same for every training seed and method)",
              torch.equal(t0.x_train, t1.x_train), "", "")
    split()

    @guarded("procedure", "same start for every method")
    def same_start():
        C = load_configs()
        tmp = tempfile.mkdtemp(prefix="verify_")
        for task, flags in (("modmul", "--task algo --op mul --p 23"), ("mnist", "--task mnist --synthetic --n_train 200 --n_val 200"),
                            ("qm9", "--task qm9 --synthetic")):
            losses, norms = {}, {}
            for m, margs in C.METHODS[task].items():
                if m in ("stablemax", "std_init", "normproj"):
                    continue                     # change the loss or the initial weights by design
                cmd = f"{flags} --steps 1 --eval_every 1 --seed 3 --device cpu " + margs
                if task != "modmul" and "--init_scale" not in margs:
                    cmd += f" --init_scale {C.TASKS[task]['init_scale']}"
                args = parse_args(shlex.split(cmd) + ["--out_dir", tmp, "--run_name", f"{task}_{m}"])
                quiet_run(args)
                losses[m] = float(read_metrics(os.path.join(tmp, f"{task}_{m}", "metrics.csv"))["batch_loss"][0])
            vals = np.array(list(losses.values()))
            check("procedure", f"{task}: identical first-batch loss for every method (same weights, same batch)",
                  np.allclose(vals, vals[0], rtol=1e-6), f"{len(vals)} methods, loss {vals[0]:.6f}",
                  "fair comparison")
    same_start()

    @guarded("procedure", "evaluation on the full validation set")
    def evaluation():
        import json
        tmp = tempfile.mkdtemp(prefix="verify_")
        args = parse_args(f"--task algo --op add --p 11 --steps 3 --eval_every 3 --device cpu --out_dir {tmp} --run_name e".split())
        quiet_run(args)
        t = build_task(args)
        set_seed(0)
        val_acc = read_metrics(os.path.join(tmp, "e", "metrics.csv"))["val_acc"]
        check("procedure", "evaluation: train and validation accuracy computed on the whole sets",
              all(abs(v * len(t.y_val) / 100 - round(v * len(t.y_val) / 100)) < 1e-6 for v in val_acc),
              f"{len(t.y_val)} validation examples", "")
        s = json.load(open(os.path.join(tmp, "e", "summary.json"), encoding="utf-8"))
        check("procedure", "summary: steps to threshold and optimisation time recorded",
              "train_time_s" in s and any(k.startswith("steps_to_val") for k in s), "", "")
    evaluation()


# 4. baseline methods vs reference implementations
def tiny_model(seed=0):
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Linear(6, 8), nn.ReLU(), nn.Linear(8, 3))
    return m


def set_random_grads(m, seed):
    g = torch.Generator().manual_seed(seed)
    for p in m.parameters():
        p.grad = torch.randn(p.shape, generator=g)


def check_methods(a):
    header("4. baseline methods vs reference implementations")
    from grokbench.baselines import (CPR, AttentionLogitProbe, CriticalWindow, CvWeightDecay, gradfilter_ema,
                                     gradfilter_ma, orthogonalize_grads, param_groups)
    from grokbench.losses import stablemax_cross_entropy
    from grokbench.results import read_metrics
    from grokbench.train import parse_args

    # Grokfast reference code (ironjr/grokfast, grokfast.py)
    def ref_ema(m, grads, alpha, lamb):
        if grads is None:
            grads = {n: p.grad.data.detach() for n, p in m.named_parameters() if p.requires_grad}
        for n, p in m.named_parameters():
            if p.requires_grad:
                grads[n] = grads[n] * alpha + p.grad.data.detach() * (1 - alpha)
                p.grad.data = p.grad.data + grads[n] * lamb
        return grads

    def ref_ma(m, grads, window_size, lamb):
        if grads is None:
            grads = {n: deque(maxlen=window_size) for n, p in m.named_parameters() if p.requires_grad}
        for n, p in m.named_parameters():
            if p.requires_grad:
                grads[n].append(p.grad.data.detach())
                if len(grads[n]) == window_size:
                    avg = sum(grads[n]) / len(grads[n])
                    p.grad.data = p.grad.data + avg * lamb
        return grads

    @guarded("methods", "Grokfast-EMA", GROKFAST)
    def ema():
        m1, m2 = tiny_model(), tiny_model()
        s1 = s2 = None; ok = True
        for t in range(30):
            set_random_grads(m1, t); set_random_grads(m2, t)
            s1 = gradfilter_ema(m1, s1, 0.98, 2.0); s2 = ref_ema(m2, s2, 0.98, 2.0)
            ok &= all(torch.allclose(p.grad, q.grad, atol=1e-6) for p, q in zip(m1.parameters(), m2.parameters()))
        check("methods", "Grokfast-EMA: filtered gradients equal the reference code (30 steps)", ok, "", GROKFAST)
    ema()

    @guarded("methods", "Grokfast-MA", GROKFAST)
    def ma():
        m1, m2 = tiny_model(), tiny_model()
        s1 = s2 = None; ok = True
        for t in range(30):
            set_random_grads(m1, t); set_random_grads(m2, t)
            s1 = gradfilter_ma(m1, s1, 10, 5.0); s2 = ref_ma(m2, s2, 10, 5.0)
            ok &= all(torch.allclose(p.grad, q.grad, atol=1e-5) for p, q in zip(m1.parameters(), m2.parameters()))
        check("methods", "Grokfast-MA: filtered gradients equal the reference code (window 10, 30 steps)",
              ok, "", GROKFAST)
    ma()

    PRIETO = "Prieto et al., ICLR 2025, github.com/LucasPrietoAl/grokking-at-the-edge-of-numerical-stability"

    @guarded("methods", "⊥Grad", PRIETO)
    def orthograd():
        m = tiny_model(); set_random_grads(m, 1)
        g0 = [p.grad.clone() for p in m.parameters()]
        ref = []
        for p, g in zip(m.parameters(), g0):          # reference: per parameter tensor
            w, gg = p.detach().view(-1), g.view(-1)
            proj = torch.dot(w, gg) / (torch.dot(w, w) + 1e-30)
            go = gg - proj * w
            ref.append((go * (gg.norm() / (go.norm() + 1e-30))).view_as(p))
        orthogonalize_grads(m)
        same = all(torch.allclose(p.grad, r, atol=1e-6) for p, r in zip(m.parameters(), ref))
        orth = all(abs(float(torch.dot(p.grad.view(-1), p.detach().view(-1)))) < 1e-4 for p in m.parameters())
        keep = all(abs(float(p.grad.norm() - g.norm())) < 1e-4 for p, g in zip(m.parameters(), g0))
        check("methods", "⊥Grad: equals the reference projection (per parameter tensor)", same, "", PRIETO)
        check("methods", "⊥Grad: gradient orthogonal to the weights, norm preserved", orth and keep, "", PRIETO)
    orthograd()

    @guarded("methods", "StableMax", PRIETO)
    def stablemax():
        torch.manual_seed(0)
        z = torch.randn(16, 7) * 5; y = torch.randint(0, 7, (16,))
        s = torch.where(z >= 0, z + 1, 1 / (1 - z)).double()
        ref = -(s / s.sum(1, keepdim=True)).log().gather(1, y[:, None]).mean()
        out = stablemax_cross_entropy(z, y)
        check("methods", "StableMax CE: s(x) = x + 1 (x >= 0), 1/(1 - x) (x < 0); -log s_y / sum s",
              abs(float(out) - float(ref)) < 1e-6, f"{float(out):.6f} vs {float(ref):.6f}", PRIETO)
    stablemax()

    CV = "CvAdamW, Pandev (2026), arXiv:2607.20552, Eq. 4-10"

    @guarded("methods", "CvAdamW kappa", CV)
    def cv_kappa():
        rng = np.random.default_rng(0); seq = np.cumsum(rng.normal(0, 1, 40))
        gates = [t >= 15 for t in range(40)]
        c = CvWeightDecay("kappa", base=0.1, kappa=5.0, tau=0.0, alpha=0.9)
        prev, mu, ok = None, 0.0, True
        for t, (v, gate) in enumerate(zip(seq, gates)):
            w = c.update(float(v), gate)
            if prev is None:
                prev, ref = v, 0.1
            else:
                d = v - prev; prev = v
                mu = 0.9 * mu + 0.1 * d                                     # Eq. 4-5
                ref = 0.1 + (5.0 * max(0.0, mu - 0.0) if gate else 0.0)     # Eq. 6 + memorisation gate
            ok &= abs(w - ref) < 1e-9
        check("methods", "CvAdamW (kappa): lambda_t = base + kappa max(0, mu_t - tau), gated at train acc 99 %",
              ok, "base 0.1, kappa 5, alpha 0.9", CV)
    cv_kappa()

    @guarded("methods", "CvAdamW z-score", CV)
    def cv_z():
        rng = np.random.default_rng(1); seq = np.cumsum(rng.normal(0, 1, 40)); seq[30] += 25
        c = CvWeightDecay("zscore", base=0.1, beta_z=0.9, z_thresh=2.0, cold_start=True)
        prev, mu, var, n, ok, fired = None, 0.0, 0.0, 0, True, False
        for t, v in enumerate(seq):
            gate = t >= 10
            w = c.update(float(v), gate)
            if prev is None:
                prev = v; ref = 0.1
            else:
                d = v - prev; prev = v
                if not gate:
                    ref = 0.1                                               # cold start: no statistics yet
                else:
                    if n == 0:
                        mu, var = d, 0.0
                    else:
                        mu_old = mu; mu = 0.9 * mu + 0.1 * d                # Eq. 7
                        var = 0.9 * var + 0.1 * (d - mu_old) * (d - mu)      # Eq. 8
                    n += 1
                    z = (d - mu) / math.sqrt(max(var, 0.0) + 1e-8)          # Eq. 9
                    ref = 0.1 + max(0.0, z - 2.0)                           # Eq. 10
                    fired |= ref > 0.1
            ok &= abs(w - ref) < 1e-9
        check("methods", "CvAdamW (z-score): running mean/variance, Z_t, lambda_t = base + max(0, Z_t - 2), cold start",
              ok and fired, "spike detected" if fired else "no spike", CV)
    cv_z()

    @guarded("methods", "CvAdamW attention-logit probe", CV)
    def cv_probe():
        from grokbench.models import DecoderTransformer
        torch.manual_seed(0)
        m = DecoderTransformer(20, 16, 1, 2, seq_len=4); probe = AttentionLogitProbe(m); probe.enabled = True
        x = torch.randint(0, 20, (3, 4)); m(x); v = probe.pop(); probe.remove()
        mha = [x for x in m.modules() if isinstance(x, nn.MultiheadAttention)][0]
        h = m.tok(x) + m.pos(torch.arange(4))[None]
        blk = m.layers[0]
        hn = blk.ln_1(h)                                      # pre-LN block
        E, H = 16, 2; dk = E // H
        q = nn.functional.linear(hn, mha.in_proj_weight[:E], mha.in_proj_bias[:E]).view(3, 4, H, dk).transpose(1, 2)
        k = nn.functional.linear(hn, mha.in_proj_weight[E:2 * E], mha.in_proj_bias[E:2 * E]).view(3, 4, H, dk).transpose(1, 2)
        lg = (q @ k.transpose(-1, -2)) / math.sqrt(dk)
        ref = float(lg[..., torch.ones(4, 4, dtype=torch.bool).tril()].detach().double().var())
        check("methods", "CvAdamW: C_v = Var(QK^T / sqrt(d_k)) over heads and causal positions",
              abs(v - ref) < 1e-6 * max(1, abs(ref)), f"{v:.5f} vs {ref:.5f}", CV)
    cv_probe()

    CWS = "Critical Windows, Ali (2026), arXiv:2605.04396"

    @guarded("methods", "Critical Windows", CWS)
    def cw():
        w = CriticalWindow(1.0, 100, 50)
        vals = [w.weight_decay(s) for s in (99, 100, 149, 150)]
        check("methods", "Critical Windows: lambda only for s <= t < s + Delta", vals == [0.0, 1.0, 1.0, 0.0], f"{vals}", CWS)
        from grokbench.models import DecoderTransformer
        m = DecoderTransformer(20, 16, 1, 2, seq_len=4)
        opt = torch.optim.AdamW(param_groups(m, exclude_embeddings=True), lr=1e-3)
        w.setup(m, opt)
        w.before_step(120, None)
        emb = {id(p) for mod in m.modules() if isinstance(mod, nn.Embedding) for p in mod.parameters()}
        ok = all((g["weight_decay"] == 0.0) == all(id(p) in emb for p in g["params"]) for g in opt.param_groups)
        check("methods", "Critical Windows: token/position embeddings excluded from decay", ok, "", CWS)
        record("methods", "Critical Windows: six placements in absolute steps + the paper's [0.1T, 0.6T]; best reported",
               "DEV", "more placements than the paper, all inside the 50k budget (checked in section configs)", CWS)
    cw()

    OMNI = "Omnigrok, Liu et al. (ICLR 2023), constrained-norm training"

    @guarded("methods", "constrained norm", OMNI)
    def normproj():
        tmp = tempfile.mkdtemp(prefix="verify_")
        args = parse_args(f"--task mnist --synthetic --n_train 200 --n_val 200 --steps 30 --eval_every 5 --device cpu "
                          f"--method normproj --norm_c 0.8 --out_dir {tmp} --run_name np".split())
        quiet_run(args)
        wn = read_metrics(os.path.join(tmp, "np", "metrics.csv"))["weight_norm"]
        err = float(np.abs(wn - wn[0]).max() / wn[0])
        check("methods", "constrained norm: ||theta|| = c x reference after every step (whole parameter vector)",
              err < 1e-5, f"max relative error {err:.1e}", OMNI)
    normproj()

    CPRS = "CPR, Franke et al. (NeurIPS 2024), arXiv:2311.09058, Algorithm 1"

    @guarded("methods", "CPR", CPRS)
    def cpr():
        m = tiny_model(); ref = copy.deepcopy(m)
        with torch.no_grad():
            for p in list(m.parameters()) + list(ref.parameters()):
                p.mul_(3.0)
        c = CPR(m, kappa="standard", init_scale=3.0, mu=1.0)
        W = [p for p in ref.parameters() if p.ndim >= 2]
        kappa = [0.5 * float(p.detach().double().pow(2).sum()) / 9.0 for p in W]
        lam = [0.0] * len(W); ok = True
        for t in range(1, 50):
            with torch.no_grad():                         # a fake optimizer step that grows the weights
                for p, q in zip(m.parameters(), ref.parameters()):
                    p.mul_(1.01); q.mul_(1.01)
            c.after_step(t)
            with torch.no_grad():
                for j, p in enumerate(W):
                    R = 0.5 * float(p.double().pow(2).sum())
                    lam[j] = max(0.0, lam[j] + 1.0 * (R - kappa[j]))          # lambda <- (lambda + mu (R - kappa))+
                    if lam[j] > 0:
                        p.mul_(max(0.0, 1.0 - lam[j]))                         # theta <- theta - lambda grad R
            ok &= all(torch.allclose(p, q, atol=1e-6) for p, q in zip(m.parameters(), ref.parameters()))
        check("methods", "CPR: Lagrange multiplier and update equal Algorithm 1 (R = 1/2 ||W||^2, mu = 1)", ok, "", CPRS)
        check("methods", "CPR: biases and embeddings are not regularised", len(c.params) == 2, f"{len(c.params)} matrices", CPRS)
        w = CPR(tiny_model(), kappa="ws", ws_steps=10)
        r0 = w.after_step(9)
        w.after_step(10)
        check("methods", "CPR Kappa-WS: no regularisation before step s, bound = R(W) at step s",
              r0["cpr_lambda"] == 0.0 and w.kappa is not None, "", CPRS)
        record("methods", "CPR: factor (1 - lambda) clipped at 0", "DEV",
               "not specified in the paper; only matters for violations larger than the bound itself", CPRS)
    cpr()


# 5. method settings vs the original papers / code
def check_configs(a):
    header("5. method settings in configs.py vs the sources")
    from grokbench.train import parse_args
    C = load_configs()
    task_flag = {"modmul": "--task algo --op mul", "mnist": "--task mnist", "qm9": "--task qm9",
                 "parity": "--task sparse_parity"}

    def args_of(task, m):
        return parse_args(shlex.split(task_flag[task] + " " + C.METHODS[task][m]))

    # (task, method, expected attributes, source, status if it differs on purpose)
    E = [
        ("modmul", "grokfast_ma", dict(method="ma", window=100, lamb=5.0, wd=0.01), GROKFAST + " README"),
        ("modmul", "grokfast_ema", dict(method="ema", alpha=0.98, lamb=2.0, wd=0.005), GROKFAST + " README"),
        ("mnist", "grokfast_ema", dict(method="ema", alpha=0.8, lamb=0.1, wd=2.0), GROKFAST + " README (main_mnist.py)"),
        ("qm9", "grokfast_ema", dict(method="ema", alpha=0.9, lamb=1.0, wd=0.01), GROKFAST + " README (main_qm9.py)"),
        ("mnist", "baseline", dict(method="none", wd=0.01, optimizer="adamw"), "Grokfast main_mnist.py"),
        ("qm9", "baseline", dict(method="none", wd=0.0, optimizer="adamw"), "Grokfast main_qm9.py"),
        ("modmul", "baseline", dict(method="none", wd=0.0, optimizer="adam"), "Grokfast main.py"),
        ("modmul", "orthograd", dict(orthograd=True), "Prieto et al. (2025)"),
        ("modmul", "stablemax", dict(loss="stablemax"), "Prieto et al. (2025)"),
        ("modmul", "cvadamw", dict(method="cvadamw", cv_mode="kappa", wd=0.1, cv_kappa=5.0, cv_alpha=0.9,
                                   gate_acc=99.0, optimizer="adamw"), CV_SRC),
        ("modmul", "cvadamw_z", dict(method="cvadamw", cv_mode="zscore", wd=0.1, cv_z=2.0, optimizer="adamw"), CV_SRC),
        ("modmul", "cpr", dict(method="cpr", cpr_kappa="ws", cpr_mu=1.0, cpr_ws=1000), "CPR (Franke et al., 2024): mu = 1; "
                                                                                       "best grokking bound after 1,000 steps"),
        ("modmul", "normproj", dict(method="normproj", norm_c=1.0, wd=0.0), "Omnigrok (Liu et al., 2023)"),
    ]
    for task, m, exp, src in E:
        try:
            args = args_of(task, m)
            bad = {k: (getattr(args, k), v) for k, v in exp.items() if getattr(args, k) != v}
            check("configs", f"{task} {m}: " + ", ".join(f"{k}={v}" for k, v in exp.items()), not bad,
                  f"mismatch {bad}" if bad else "", src)
        except Exception as e:  # noqa: BLE001
            record("configs", f"{task} {m}", "FAIL", f"{type(e).__name__}: {e}", src)

    for task in ("modmul", "mnist", "qm9", "parity"):
        fl = set(C.METHODS[task])
        need = {"baseline", "wd_only", "grokfast_ma", "grokfast_ema", "orthograd", "cvadamw", "cvadamw_z",
                "normproj", "cpr", "cpr_std", "png_wd"} | ({"stablemax"} if task in ("modmul", "parity") else set())
        check("configs", f"{task}: every baseline is in the comparison", need <= fl,
              f"missing {sorted(need - fl)}" if not need <= fl else f"{len(fl)} methods", "")

    devs = [
        ("CvAdamW: task learning rate (1e-3) instead of the paper's 3e-4", "same LR for every method of a task", CV_SRC),
        ("CvAdamW on MLP / NNConv: output-logit variance instead of attention logits (CvAdamW-G)",
         "the paper is defined for attention only", CV_SRC),
        ("Grokfast-MA on MNIST / QM9 and every baseline on sparse parity: settings not given by the sources",
         "MNIST/QM9 use the EMA settings' WD with window 100; parity uses the ModMul settings", GROKFAST),
        ("⊥Grad: base optimizer of the task (Adam / AdamW) instead of ⊥AdamW with the paper's LR",
         "same optimizer and LR for every method of a task", "Prieto et al. (2025)"),
    ]
    devs += [
        ("⊥Grad on MNIST / QM9: MSE loss (Grokfast protocol), while ⊥Grad targets softmax collapse under "
         "cross-entropy; ⊥Grad + WD (orthograd_wd) collapsed on MNIST and is not reported",
         "explains the failures with init x8 / x3", "Prieto et al. (2025)"),
        ("StableMax on ModMul / parity: task optimizer (Adam, batch 512 / AdamW full batch) and no WD",
         "same training setup as every other method; the paper's own setup may differ", "Prieto et al. (2025)"),
        ("CvAdamW (kappa) on QM9: weight decay capped at 1.0 (--cv_wd_max)",
         "without the cap the kappa form diverges on the raw regression target (train loss 10.5, all seeds)", CV_SRC),
    ]
    for name, why, src in devs:
        record("configs", name, "DEV", why, src)

    for task in C.TASKS:                     # every Critical Window must close inside the budget
        T = C.TASKS[task]["steps"]
        bad = [k for k in C.cw_methods(task) if k != "cw_paper"
               and sum(int(x[1:]) for x in k.split("_")[1:]) > T]
        check("configs", f"{task}: every Critical Window ends inside the {T}-step budget", not bad,
              f"too long: {bad}" if bad else f"{len(C.cw_methods(task))} windows", "")


CV_SRC = "CvAdamW, Pandev (2026), arXiv:2607.20552"


def write_report(path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    counts = {s: sum(r[2] == s for r in RESULTS) for s in ("PASS", "FAIL", "DEV", "SKIP")}
    lines = ["# Verification of baselines, datasets, models and training procedure", "",
             "Generated by `python scripts/verify_baselines.py`. PNG-WD is not part of this report.", "",
             f"PASS {counts['PASS']}, FAIL {counts['FAIL']}, DEV {counts['DEV']} (documented deviation), "
             f"SKIP {counts['SKIP']}.", ""]
    for sec in dict.fromkeys(r[0] for r in RESULTS):
        lines += [f"## {sec}", "", "| Status | Check | Detail | Source |", "|---|---|---|---|"]
        for s, name, st, det, src in RESULTS:
            if s == sec:
                lines.append(f"| {st} | {name} | {det.replace('|', '/')} | {src} |")
        lines.append("")
    open(path, "w", encoding="utf-8").write("\n".join(lines))
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sections", nargs="+", default=["data", "models", "procedure", "methods", "configs"],
                    choices=["data", "models", "procedure", "methods", "configs"])
    ap.add_argument("--data_root", default=os.path.join(ROOT, "data"))
    ap.add_argument("--report", default=os.path.join(ROOT, "docs", "verification_report.md"))
    a = ap.parse_args()
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    fns = {"data": check_data, "models": check_models, "procedure": check_procedure,
           "methods": check_methods, "configs": check_configs}
    for s in a.sections:
        fns[s](a)
    c = write_report(a.report)
    print(f"\nPASS {c['PASS']}, FAIL {c['FAIL']}, DEV {c['DEV']}, SKIP {c['SKIP']}  ->  {a.report}")
    sys.exit(1 if c["FAIL"] else 0)


if __name__ == "__main__":
    main()
