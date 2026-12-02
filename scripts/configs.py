"""Every experiment setting in one place: tasks, methods, ablations, extra experiments, table labels.

run_all.py reads what to run, run_paper.py in which order, make_tables.py how to report it.
A method is a string of grokbench.train flags; a flag given later overrides an earlier one.
"""
from __future__ import annotations

import shlex
from dataclasses import dataclass

# Tasks. 50,000 steps for every method, evaluated every 10 steps at the start so that steps to
# threshold have the same resolution. The MNIST baseline runs 100,000 steps (Grokfast budget),
# because its final val acc defines the MNIST threshold.
TASKS = {
    "modmul": dict(arch="transformer", steps=50_000, eval_every=25, dense_until=3_000, init_scale=1.0,
                   flags="--threshold 95 --stop_after 0", seeds=[1, 2, 3, 4, 5], table=[]),
    "mnist": dict(arch="mlp", steps=50_000, eval_every=250, dense_until=5_000, init_scale=8.0,
                  flags="--threshold 85", seeds=[1, 2, 3, 4, 5], long={"baseline": 100_000},
                  table=["--rel", "0.95", "--rel_ref", "baseline"]),
    "qm9": dict(arch="nnconv", steps=50_000, eval_every=250, dense_until=5_000, init_scale=3.0,
                flags="--loss_threshold 1.0", seeds=list(range(1, 11)), table=["--le", "1.0"]),
    "parity": dict(arch="mlp", steps=50_000, eval_every=100, dense_until=5_000, init_scale=1.0,
                   flags="--threshold 95 --stop_after 0", seeds=list(range(1, 11)), table=[]),
}
DENSE_EVERY = 10
REGRESSION = {"qm9"}


def train_task_flags(task, op="mul", p=97):
    return {"modmul": f"--task algo --op {op} --p {p}", "parity": "--task sparse_parity"}.get(task, f"--task {task}")


def out_name(task, op="mul", p=97):
    return f"modmul_{op}" + (f"_p{p}" if p != 97 else "") if task == "modmul" else task


# PNG-WD per task (paper table "Settings of PNG-WD"): two phases split at the memorisation step
# s1, and the norm gate (lambda_norm 8, p 2, c 1). --norm_if_large turns the gate off when the
# initial norm is not above the standard-init norm (ModMul, parity), on otherwise (MNIST, QM9).
NORM = "--wd_norm 8 --norm_power 2 --norm_if_large"
PNG = {
    "modmul": "--method png_wd --auto_s1 train_acc --wd_mode coupled "
              "--p1_wd 0 --p2_wd 0.01,0.05 --p2_shape exp --p2_len 500 " + NORM,
    "mnist": "--method png_wd --auto_s1 train_acc --p1_wd 0.01 --p2_wd 0.01 " + NORM,
    "qm9": "--method png_wd --auto_s1 train_loss --gate_r2 0.99 --p1_wd 0 --p2_wd 0.01 " + NORM,
    "parity": "--method png_wd --auto_s1 train_acc --p1_wd 0 --p2_wd 0.1,1.0 --p2_shape exp --p2_len 2000 " + NORM,
}
# Grokfast-EMA alpha / lamb of each task, used by the ablation "+ gradient EMA"
EMA = {"modmul": "--p2_ema --p2_alpha 0.98 --p2_lamb 2.0", "mnist": "--p2_ema --p2_alpha 0.8 --p2_lamb 0.1",
       "qm9": "--p2_ema --p2_alpha 0.9 --p2_lamb 1.0", "parity": "--p2_ema --p2_alpha 0.98 --p2_lamb 2.0"}

# Methods. Baselines keep the settings of their sources (Grokfast main*.py, papers); see
# scripts/verify_baselines.py for the checks and documented deviations.
_COMMON = {
    "orthograd": "--orthograd --wd 0",                                     # ⊥Grad (Prieto et al., 2025)
    "cvadamw": "--optimizer adamw --method cvadamw --cv_mode kappa --wd 0.1",
    "cvadamw_z": "--optimizer adamw --method cvadamw --cv_mode zscore --wd 0.1",
    "normproj": "--method normproj --norm_c 1.0 --wd 0",                   # constrained norm (Omnigrok)
    "cpr": "--optimizer adamw --method cpr --cpr_kappa ws --cpr_ws 1000",   # CPR Kappa-WS
    "cpr_std": "--optimizer adamw --method cpr --cpr_kappa standard",      # CPR, standard-init bound
}
METHODS = {
    "modmul": {   # Grokfast main.py: Adam, lr 1e-3, beta2 0.98, batch 512
        "baseline": "--wd 0",
        "wd_only": "--optimizer adamw --wd 1.0",
        "grokfast_ma": "--method ma --window 100 --lamb 5.0 --wd 0.01",
        "grokfast_ema": "--method ema --alpha 0.98 --lamb 2.0 --wd 0.005",
        "stablemax": "--loss stablemax",
        **_COMMON,
        "png_wd": PNG["modmul"],
    },
    "mnist": {    # Grokfast main_mnist.py: 1,000 images, MLP, MSE, init x8, AdamW lr 1e-3 wd 0.01
        "baseline": "--wd 0.01",
        "wd_only": "--wd 2.0",
        "grokfast_ma": "--method ma --window 100 --lamb 0.1 --wd 2.0",
        "grokfast_ema": "--method ema --alpha 0.8 --lamb 0.1 --wd 2.0",
        **_COMMON,
        "orthograd_wd": "--orthograd --wd 2.0",                  # ⊥Grad with the wd_only decay
        "normproj": "--method normproj --norm_c 1.0 --wd 0.01",
        "std_init": "--wd 0.01 --init_scale 1",                 # oracle: no large initialisation
        "png_wd": PNG["mnist"],
    },
    "qm9": {      # Grokfast main_qm9.py: 100 molecules, NNConv, raw alpha, init x3, AdamW wd 0
        "baseline": "--wd 0",
        "wd_only": "--wd 0.01",
        "grokfast_ma": "--method ma --window 100 --lamb 1.0 --wd 0.01",
        "grokfast_ema": "--method ema --alpha 0.9 --lamb 1.0 --wd 0.01",
        **_COMMON,
        "orthograd_wd": "--orthograd --wd 0.01",
        "cvadamw": _COMMON["cvadamw"] + " --gate_r2 0.99 --cv_wd_max 1.0",  # cap: the kappa form diverges
        "cvadamw_z": _COMMON["cvadamw_z"] + " --gate_r2 0.99",
        "std_init": "--wd 0 --init_scale 1",
        "png_wd": PNG["qm9"],
    },
    "parity": {   # sparse parity (k = 3 of 43 bits): MLP 2x200, AdamW, full batch, standard init
        "baseline": "--wd 0",
        "wd_only": "--wd 1.0",
        "grokfast_ma": "--method ma --window 100 --lamb 5.0 --wd 0.1",
        "grokfast_ema": "--method ema --alpha 0.98 --lamb 2.0 --wd 0.1",
        "stablemax": "--loss stablemax",
        **_COMMON,
        "png_wd": PNG["parity"],
    },
}

# Critical Windows: lambda inside [start, start + length) (absolute steps, inside the 50k budget),
# plus the paper's window [0.1 T, 0.6 T]. The best placement is reported.
CW = {
    "modmul": dict(wd=1.0, starts=[100, 300, 500], lens=[1000, 2000], flags="--optimizer adamw"),
    "mnist": dict(wd=2.0, starts=[1000, 5000, 20000], lens=[10000, 25000], flags=""),
    "qm9": dict(wd=0.01, starts=[500, 5000, 10000], lens=[20000, 25000], flags=""),
    "parity": dict(wd=1.0, starts=[100, 500, 2000], lens=[5000, 10000], flags=""),
}


def cw_methods(task):
    c = CW[task]
    out = {f"cw_s{s}_l{n}": f"{c['flags']} --method window --wd {c['wd']} --win_start {s} --win_len {n}"
           for s in c["starts"] for n in c["lens"]}
    out["cw_paper"] = f"{c['flags']} --method window --wd {c['wd']} --win_start_frac 0.1 --win_end_frac 0.6"
    return out


# Equal tuning budget: 6 configurations per method on seed 0; the best runs on the paper seeds as
# "<method>_tuned". Each entry is appended to the method's own flags.
_CPR = [f"--cpr_kappa ws --cpr_ws {w}" for w in (300, 1000, 3000)] + ["--cpr_kappa init"] + \
       [f"--cpr_kappa standard --cpr_k {k}" for k in (1.0, 2.0)]
_NORMPROJ = [f"--norm_c {c}" for c in (0.5, 0.6, 0.7, 0.8, 1.0, 1.2)]
TUNE = {
    "modmul": {
        "wd_only": [f"--wd {w}" for w in (0.1, 0.3, 1, 2, 3, 5)],
        "grokfast_ema": [f"--alpha {a} --lamb {l}" for a, l in ((0.98, 2), (0.98, 5), (0.95, 2), (0.9, 5),
                                                                (0.99, 1), (0.98, 1))],
        "cvadamw": [f"--wd {b} --cv_kappa {k}" for b in (0.03, 0.1, 0.3) for k in (2, 5)],
        "normproj": [f"--norm_c {c}" for c in (0.6, 0.7, 0.8, 0.9, 1.0, 1.2)],
        "cpr": [f"--cpr_kappa ws --cpr_ws {w}" for w in (20, 100, 300, 500, 1000)] + ["--cpr_kappa init"],
        "png_wd": [f"--wd_norm {n} --p2_wd {w}" for n in (4, 8) for w in ("0.01,0.05", "0.02,0.1", "0.05,0.2")],
    },
    "mnist": {
        "wd_only": [f"--wd {w}" for w in (0.1, 0.3, 1, 2, 4, 8)],
        "grokfast_ema": [f"--alpha {a} --lamb {l}" for a in (0.8, 0.98) for l in (0.1, 1, 5)],
        "cvadamw": [f"--wd {b} --cv_kappa {k}" for b in (0.1, 0.3, 1.0) for k in (2, 5)],
        "normproj": _NORMPROJ, "cpr": _CPR,
        "png_wd": [f"--wd_norm {n} --p1_wd {w} --p2_wd {w} --p3_wd {w}" for n in (4, 8, 16) for w in (0.01, 0.1)],
    },
    "qm9": {
        "wd_only": [f"--wd {w}" for w in (0.001, 0.01, 0.03, 0.1, 0.3, 1)],
        "grokfast_ema": [f"--alpha {a} --lamb {l}" for a in (0.9, 0.98) for l in (1, 2, 5)],
        "cvadamw": [f"--wd {b} --cv_kappa {k}" for b in (0.01, 0.03, 0.1) for k in (2, 5)],
        "normproj": _NORMPROJ, "cpr": _CPR,
        "png_wd": [f"--wd_norm {n} --p2_wd {w} --p3_wd {w}" for n in (4, 8, 16) for w in (0, 0.01)],
    },
    "parity": {
        "wd_only": [f"--wd {w}" for w in (0.1, 0.3, 1, 2, 3, 5)],
        "grokfast_ema": [f"--alpha {a} --lamb {l}" for a in (0.9, 0.98) for l in (1, 2, 5)],
        "cvadamw": [f"--wd {b} --cv_kappa {k}" for b in (0.03, 0.1, 0.3) for k in (2, 5)],
        "normproj": _NORMPROJ, "cpr": _CPR,
        "png_wd": [f"--wd_norm {n} --p2_wd {w}" for n in (4, 8) for w in ("0.1,1.0", "0.3,3.0", "0.03,0.3")],
    },
}


def tune_methods(task):
    return {f"tune_{m}__{i}": METHODS[task][m] + " " + g
            for m, grid in TUNE[task].items() for i, g in enumerate(grid)}


# Ablation of PNG-WD: each variant changes one thing and answers one question.
#   A components   B phases   C turning gates   D norm gate
# Fixed-s1 variants use {S1*k} = k x the online s1 of png_wd for the same seed (filled by run_all.py).
@dataclass
class Variant:
    key: str           # run name: <arch>_<key>_s<seed>
    group: str
    label: str
    question: str
    args: str          # PNG-WD flags with the change appended


def flag(args, name, default=None):
    """Value of the last occurrence of a flag in an argument string."""
    toks = shlex.split(args)
    vals = [toks[i + 1] for i, t in enumerate(toks[:-1]) if t == name]
    return vals[-1] if vals else default


def first(v):
    return float(str(v).split(",")[0])


def gate_on(task):
    """The norm gate acts only with a large initialisation (--norm_if_large)."""
    return TASKS[task]["init_scale"] > 1


def ablation(task):
    png = PNG[task]
    p1, p2, p3 = flag(png, "--p1_wd", "0"), flag(png, "--p2_wd", "0"), flag(png, "--p3_wd", "0")
    A, B, C, D = "A. Components", "B. Phases", "C. Turning gates", "D. Norm gate"
    # the phases change something only if the Comprehension WD differs from the Warm-up WD
    phased = {float(x) for x in p2.split(",")} != {first(p1)} or "--auto_s2" in png
    v = [Variant("abl_no_norm", A, "Phases only (no norm gate)", "What does the norm gate add?",
                 f"{png} --wd_norm 0")]
    if phased:
        v.append(Variant("abl_no_phases", A, "Norm gate only (one phase, constant WD)", "What do the phases add?",
                         f"{png} --auto_s1 none --s1 0 --auto_s2 none --p2_wd {p1} --p2_len 0"))
    v += [
        Variant("abl_plus_ema", A, "+ gradient EMA in Comprehension", "Does a gradient filter still help?",
                f"{png} {EMA[task]}"),
    ]
    if first(p1) != first(p2):
        v.append(Variant("abl_no_warmup_wd", B, f"Warm-up: WD {first(p2):g} from step 0",
                         "Does delaying WD until memorisation help?", f"{png} --p1_wd {first(p2):g}"))
    if phased:
        v.append(Variant("abl_no_wd_raise", B, "Comprehension: WD not raised", "Does raising WD after s1 help?",
                         f"{png} --p2_wd {p1} --p3_wd {p1}"))
    # Stabilization variants only when PNG-WD has a third phase (online s2) and the run continues
    # after the threshold (ModMul and parity stop at it, before s2 can fire)
    if "--auto_s2" in png and "--stop_after 0" not in TASKS[task]["flags"]:
        v += [
            Variant("abl_no_stabilization", B, "No Stabilization phase", "Is a final phase after grokking needed?",
                    f"{png} --auto_s2 none"),
            Variant("abl_no_lr_drop", B, "Stabilization without LR drop", "Does the LR drop help or freeze training?",
                    f"{png} --p3_lr_scale 1"),
            Variant("abl_s2_no_hold", B, "s2 without holding (2 evaluations)", "Does an early s2 hurt?",
                    f"{png} --s2_hold 0"),
        ]
    elif "--stop_after 0" not in TASKS[task]["flags"]:
        # optional third phase after s2 (val held 2,000 steps): LR drop, or a new WD with the LR unchanged
        s2 = f"{png} --auto_s2 {'val_loss' if task in REGRESSION else 'val_acc'} --s2_hold 2000"
        w2 = float(flag(png, "--p2_wd", "0").split(",")[-1])
        v.append(Variant("abl_third_phase", B, "+ phase 3: LR x0.1 after s2",
                         "Does lowering the LR after grokking help?", f"{s2} --p3_wd {w2:g} --p3_lr_scale 0.1"))
        for k in (0, 0.1, 0.5, 5, 10):
            v.append(Variant(f"abl_third_wd_x{k:g}", B, f"+ phase 3: WD x{k:g} after s2, same LR",
                             "Does changing the WD after grokking help?",
                             f"{s2} --p3_wd {k * w2:g} --p3_lr_scale 1"))
    if phased:                                 # s1 matters only when the phases differ
        v.append(Variant("abl_s1_min", C, "s1 not before step 500", "Does a too early s1 (fast memorisation) hurt?",
                         f"{png} --s1_min_step 500"))
        for k in (0.5, 1.0, 2.0):
            v.append(Variant(f"abl_s1_fixed_x{k:g}", C, f"Fixed s1 = {k:g} x online s1",
                             "Is detecting s1 online better than a fixed step?",
                             f"{png} --auto_s1 none --s1 {{S1*{k:g}}}"))
    if not gate_on(task):                      # standard init: the gate is off, only test switching it on
        return [x for x in v if x.key != "abl_no_norm"] + [
            Variant("abl_gate_always", D, "Gate on even with a standard init",
                    "Does the gate hurt when the init is standard?", f"{png} --no-norm_if_large")]
    v += [
        Variant("abl_fresh_ref", D, "rho_ref from a fresh default init", "Must the init scale be known?",
                f"{png} --norm_ref fresh_init"),
        Variant("abl_ref_at_s1", D, "rho_ref = norm at s1", "Should the gate only stop further growth?",
                f"{png} --norm_ref at_s1"),

        Variant("abl_norm_in_optimizer_wd", D, "Gate term added to the optimizer WD",
                "Does the way the gate is applied matter?", f"{png} --norm_mode wd"),
    ]
    if task != "modmul":
        v.append(Variant("abl_adam", D, "Adam instead of AdamW (gate only)", "Does the method need AdamW?",
                         f"{png} --optimizer adam --p1_wd 0 --p2_wd 0 --p3_wd 0"))
    return v


# Sensitivity: one hyperparameter at a time (the default value is png_wd itself)
@dataclass
class Point:
    key: str
    block: str         # norm | ref | s1 | wd2
    value: str         # shown in the table
    x: float           # position in the figure
    args: str


SENS_BLOCKS = {"norm": "Gate strength lambda_norm, power p", "ref": "Gate threshold c",
               "s1": "Memorisation threshold of s1", "wd2": "Comprehension weight decay (scale)"}


def sensitivity(task, lams=(2, 4, 8, 16), powers=(1, 2, 3)):
    png = PNG[task]
    pts = [] if not gate_on(task) else [Point(f"sens_norm_n{l:g}_p{q:g}", "norm", f"{l:g}, {q:g}", l, f"{png} --wd_norm {l:g} --norm_power {q:g}")
           for l in lams for q in powers if (l, q) != (8, 2)]
    if gate_on(task):
        pts += [Point(f"sens_ref_c{c:g}", "ref", f"{c:g}", c, f"{png} --norm_c {c:g}") for c in (0.8, 1.2, 1.5)]
    p1, p2 = flag(png, "--p1_wd", "0"), flag(png, "--p2_wd", "0")
    if {float(x) for x in p2.split(",")} == {first(p1)}:
        pass                                   # no phase change: the s1 threshold has no effect
    elif task in REGRESSION:
        pts += [Point(f"sens_s1_r{r:g}", "s1", f"{r:g}", r, f"{png} --gate_r2 {r:g}") for r in (0.9, 0.95, 0.999)]
    else:
        pts += [Point(f"sens_s1_acc{a:g}", "s1", f"{a:g}", a, f"{png} --gate_acc {a:g}") for a in (90, 95, 99.9)]
    if any(float(x) > 0 for x in p2.split(",")):
        for k in (0.25, 4.0):
            scaled = ",".join(f"{float(x) * k:g}" for x in p2.split(","))
            pts.append(Point(f"sens_wd2_x{k:g}", "wd2", f"x{k:g}", k, f"{png} --p2_wd {scaled}"))
    return pts


def sens_default(task, block):
    """(value, x) of png_wd itself in a sensitivity block."""
    return {"norm": ("8, 2", 8.0), "ref": ("1", 1.0), "wd2": ("x1", 1.0),
            "s1": ("0.99", 0.99) if task in REGRESSION else ("99", 99.0)}[block]


# Stability after grokking (ModMul, parity; paper section "The Stabilization phase"): 5,000 steps
# past the threshold, with and without a Stabilization phase (s2 = val acc >= 95 %, then LR or WD
# changed). ModMul also runs 20,000 steps past the threshold for the best Stabilization settings.
POST_STEPS = 5000
POST_LONG = 20000
POST_WD_UP = {"modmul": 4, "parity": 2}          # WD raise in phase 3: 0.05 -> 0.2, 1.0 -> 2.0
POST_BASELINES = {"modmul": ["wd_only", "grokfast_ema"], "parity": ["wd_only", "orthograd"]}


def post_methods(task):
    if task not in POST_WD_UP:
        return {}
    keep = f"--stop_after {POST_STEPS}"
    s2 = f"{PNG[task]} --auto_s2 val_acc"
    w2 = float(flag(PNG[task], "--p2_wd", "0").split(",")[-1])
    up = POST_WD_UP[task]
    out = {"post_png_wd": f"{PNG[task]} {keep}"}
    out.update({f"post_{m}": f"{METHODS[task][m]} {keep}" for m in POST_BASELINES[task]})
    out.update({
        "post_png_p3_lr": f"{s2} --p3_wd {w2:g} --p3_lr_scale 0.1 {keep}",
        "post_png_p3_wd0": f"{s2} --p3_wd 0 --p3_lr_scale 1 {keep}",
        f"post_png_p3_wdx{up}": f"{s2} --p3_wd {up * w2:g} --p3_lr_scale 1 {keep}",
    })
    if task == "modmul":
        long = f"--stop_after {POST_LONG}"
        out.update({
            "post_grokfast_ema_long": f"{METHODS[task]['grokfast_ema']} {long}",
            "post_png_p3_lr_long": f"{s2} --p3_wd {w2:g} --p3_lr_scale 0.1 {long}",
            "post_png_p3_lr_wd01_long": f"{s2} --p3_wd {0.1 * w2:g} --p3_lr_scale 0.1 {long}",
        })
    return out


# Extra experiments of the paper. Each one reruns png_wd with a few flags added, in its own folder
# runs/<name>/<task folder>, so the run names stay <arch>_png_wd_s<seed>.
#   SHAPE_BETA  ModMul: shape of the Comprehension rise, smoothing of the s1 detector (sensitivity)
#   AUTO_WD     ModMul, parity: automatic Comprehension decay from 3 start values
#   INIT_PAPER  MNIST: initialisation x1, x2, x4 (x8 is the main MNIST run)
SHAPE_BETA = {
    "shape_linear": "--p2_shape linear",
    "shape_cosine": "--p2_shape cosine",
    "shape_jump": "--p2_shape const --p2_wd 0.05",
    "beta_0.5": "--s1_beta 0.5",
    "beta_0.99": "--s1_beta 0.99",
}
AUTO_WD = {             # start value: 0.25, 1 and 4 x the tuned start (ModMul 0.01, parity 0.1)
    "auto_x0.25": {"modmul": "--p2_auto --p2_wd 0.0025", "parity": "--p2_auto --p2_wd 0.025"},
    "auto_x1": {"modmul": "--p2_auto --p2_wd 0.01", "parity": "--p2_auto --p2_wd 0.1"},
    "auto_x4": {"modmul": "--p2_auto --p2_wd 0.04", "parity": "--p2_auto --p2_wd 0.4"},
}
INIT_PAPER = dict(scales=[1, 2, 4], seeds=[1, 2, 3], steps=50_000,
                  methods=["baseline", "wd_only", "grokfast_ema", "normproj", "png_wd", "abl_no_norm"])


# All runnable methods of a task, and the aliases accepted by run_all.py --methods
def all_methods(task):
    return {**METHODS[task], **cw_methods(task), **tune_methods(task), **post_methods(task),
            **{v.key: v.args for v in ablation(task)}, **{p.key: p.args for p in sensitivity(task)}}


def paper_ablation(task):
    """Ablation and sensitivity runs reported in the paper (a subset of ablation() + sensitivity())."""
    abl, sens = [v.key for v in ablation(task)], [p.key for p in sensitivity(task)]
    if task in ("modmul", "mnist"):
        return abl + sens
    if task == "qm9":
        return [k for k in abl if k == "abl_no_norm" or k.startswith("abl_third")]
    return [k for k in abl if not k.startswith("abl_s1_fixed")]          # parity


ALIASES = {
    "paper_ablation": paper_ablation,
    "critical_window": lambda t: list(cw_methods(t)),
    "ablation": lambda t: [v.key for v in ablation(t)],
    "sensitivity": lambda t: [p.key for p in sensitivity(t)],
    "tune": lambda t: list(tune_methods(t)),
    "post": lambda t: list(post_methods(t)),
}

# Numbers published by Grokfast (Lee et al., 2024; one run each, GTX 1080 Ti), shown under the
# comparison table for reference. ModMul: Table 3 / README; MNIST: Table 4 and Sec. 4.2 (final acc);
# QM9: Table 5 (minimum val loss only, on Grokfast's own target scale).
PUBLISHED = {
    "modmul": [("Baseline", dict(steps=39890)), ("Grokfast-MA", dict(steps=790)), ("Grokfast-EMA", dict(steps=910))],
    "mnist": [("Baseline", dict(steps=44022, final=89.8)), ("Grokfast-EMA", dict(steps=2001, final=91.2))],
    "qm9": [("Baseline", dict(min_loss=0.00659)), ("Grokfast-EMA", dict(min_loss=0.00348))],
}

# What each task reports (make_tables.py). Steps to the threshold everywhere; MNIST also the final val
# acc (Grokfast reports it); QM9 the minimum val loss (Grokfast's metric) and the final val loss.
# ModMul and parity stop at the threshold, so their final acc is reported only for the post runs.
METRICS = {
    "modmul": dict(final=False, minloss=False),
    "parity": dict(final=False, minloss=False),
    "mnist": dict(final=True, minloss=False),
    "qm9": dict(final=False, minloss=True),
}

# Rows of the main comparison tables. Run but not shown: StableMax (changes the loss, not the
# optimisation) and ⊥Grad + WD (our own variant; collapses on MNIST).
PAPER_ROWS = ["baseline", "wd_only", "grokfast_ma", "grokfast_ema", "orthograd", "cvadamw", "cvadamw_z", "cw",
              "normproj", "cpr", "cpr_std", "std_init", "png_wd"]

# Row labels of the tables
LABELS = {
    "baseline": "Baseline", "wd_only": "AdamW, WD", "grokfast_ma": "Grokfast-MA", "grokfast_ema": "Grokfast-EMA",
    "orthograd": "⊥Grad", "orthograd_wd": "⊥Grad + WD", "stablemax": "StableMax", "cvadamw": "CvAdamW (kappa)",
    "cvadamw_z": "CvAdamW (z-score)", "cw": "Critical Windows", "normproj": "Constrained norm (Omnigrok)",
    "cpr": "CPR (Kappa-WS)", "cpr_std": "CPR (standard-init bound)", "std_init": "Standard init (oracle)",
    "png_wd": "PNG-WD",
    "post_png_wd": "PNG-WD (2 phases)", "post_wd_only": "AdamW, WD", "post_grokfast_ema": "Grokfast-EMA",
    "post_png_p3_lr": "PNG-WD + phase 3: LR x0.1", "post_png_p3_wd0": "PNG-WD + phase 3: WD 0",
    "post_orthograd": "⊥Grad", "post_grokfast_ema_long": "Grokfast-EMA (20k)",
    "post_png_p3_lr_long": "PNG-WD + phase 3: LR x0.1 (20k)",
    "post_png_p3_lr_wd01_long": "PNG-WD + phase 3: LR x0.1, WD x0.1 (20k)", "post_png_p3_wdx4": "PNG-WD + phase 3: WD x4",
    "post_png_p3_wdx2": "PNG-WD + phase 3: WD x2",
    **{f"{m}_tuned": f"{LAB}, tuned" for m, LAB in (("wd_only", "AdamW WD"), ("grokfast_ema", "Grokfast-EMA"),
                                                    ("cvadamw", "CvAdamW"), ("normproj", "Constrained norm"),
                                                    ("cpr", "CPR"), ("png_wd", "PNG-WD"))},
}
