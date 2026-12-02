"""Unit tests: data, metrics, PNG-WD (phases, turning gates, norm gate), baselines."""
import math

import pytest
import torch

from grokbench import baselines as B
from grokbench.data import Sampler, algo_task, collate_graphs, mnist_task, qm9_task, sparse_parity_task
from grokbench.metrics import coef_variation, gini, norm_tensor, topk_share
from grokbench.models import MLP, DecoderTransformer
from grokbench.pngwd import PNGWD, Phase, Turning, schedule


# data
def test_modmul_matches_grokfast_size():
    t = algo_task("mul", 97, 0.5, seed=0)
    assert t.meta["n_total"] == 97 * 96 and len(t.y_train) == len(t.y_val) == 4656
    x = t.x_train[0]
    assert x[1] == 97 and x[3] == 98 and t.y_train[0] == (x[0] * x[2]) % 97


def test_division_uses_modular_inverse():
    t = algo_task("div", 7, 1.0)
    assert all((int(z) * int(r[2])) % 7 == int(r[0]) for r, z in zip(t.x_train, t.y_train))


def test_split_is_disjoint():
    t = algo_task("add", 11, 0.5, onehot=True)
    assert not {tuple(r.tolist()) for r in t.x_train} & {tuple(r.tolist()) for r in t.x_val}


def test_parity_labels():
    t = sparse_parity_task(3, 5, 200)
    assert torch.equal(t.y_train, (t.x_train[:, :3].sum(1) % 2).long())


def test_synthetic_mnist_qm9_shapes():
    assert mnist_task(n_train=50, n_val=20, synthetic=True).x_train.shape == (50, 784)
    q = qm9_task(synthetic=True)                       # Grokfast protocol: 100 molecules, 50/50
    assert len(q.train) == len(q.val) == 50
    x, ei, b, y, ea = collate_graphs(q.train[:4])
    assert b.max() == 3 and y.shape == (4,) and ei.max() < x.shape[0]


def test_sampler_covers_epoch():
    s = Sampler(10, 3, seed=0)
    assert len(set(torch.cat([s.next() for _ in range(3)]).tolist())) == 9


# metrics
def test_inequality_metrics():
    flat, one = torch.ones(100), torch.zeros(100)
    one[0] = 1.0
    assert gini(flat) == pytest.approx(0, abs=1e-9) and gini(one) == pytest.approx(0.99)
    assert coef_variation(flat) == pytest.approx(0, abs=1e-9) and topk_share(one) == pytest.approx(1.0)
    ps = [torch.ones(3), torch.ones(4)]
    assert float(norm_tensor(ps)) == pytest.approx(math.sqrt(7))


# PNG-WD
def test_schedule_shapes():
    assert schedule(0, 100, 0.01, 0.05, "exp") == pytest.approx(0.01)
    assert schedule(100, 100, 0.01, 0.05, "exp") == pytest.approx(0.01 + 0.04 * (1 - math.exp(-5)))
    assert schedule(50, 100, 0.0, 1.0, "linear") == pytest.approx(0.5)
    assert schedule(10, 100, 0.3, 1.0, "const") == 0.3


def make_png(**kw):
    phases = [Phase(0.0), Phase(0.1, 0.2, "linear"), Phase(0.05, lr_scale=0.1)]
    return PNGWD(phases, Turning("none", "none"), 100, s1=10, s2=30, **kw)


def test_phase_boundaries_wd_and_lr():
    c = make_png()
    assert [c.phase(s) for s in (1, 10, 11, 30, 31)] == [1, 1, 2, 2, 3]
    assert c.weight_decay(11) == pytest.approx(0.1 + 0.1 / 20) and c.weight_decay(50) == 0.05
    assert c.lr_scale(31) == 0.1


def test_decoupled_and_coupled_modes():
    m = MLP([4, 3, 2])
    for p in m.parameters():
        p.grad = torch.zeros_like(p)
    c = make_png()
    opt = torch.optim.AdamW(B.param_groups(m, False), lr=0.1)
    c.setup(m, opt)
    c.before_step(50, None)
    assert opt.param_groups[0]["weight_decay"] == 0.05
    c = make_png(wd_mode="coupled")
    c.setup(m, opt)
    c.before_step(50, None)
    assert opt.param_groups[0]["weight_decay"] == 0.0
    p = next(m.parameters())
    assert torch.allclose(p.grad, 0.05 * p.detach())


def test_norm_gate_shrink_formula():
    m = MLP([4, 8, 2])
    opt = torch.optim.SGD(m.parameters(), lr=0.01)
    rho = float(norm_tensor(list(m.parameters()))) / 2              # norm is 2 rho -> ratio 2
    c = make_png(wd_norm=8.0, norm_power=2.0, ref_norm=rho)
    c.setup(m, opt)
    for p in m.parameters():
        p.grad = torch.zeros_like(p)
    before = [p.detach().clone() for p in m.parameters()]
    info = c.before_step(50, None)
    factor = 1 - 0.01 * 8.0 * (2 - 1) ** 2
    assert float(info["norm_ratio"]) == pytest.approx(2.0, rel=1e-5)
    assert all(torch.allclose(p, b * factor, atol=1e-6) for p, b in zip(m.parameters(), before))


def test_norm_if_large_turns_gate_off_at_standard_init():
    m = MLP([4, 8, 2])
    rho = float(norm_tensor(list(m.parameters())))
    c = make_png(wd_norm=8.0, ref_norm=rho, norm_if_large=True)
    c.setup(m, torch.optim.SGD(m.parameters(), lr=0.01))
    assert c.wd_norm == 0.0


def test_s1_gate_and_min_step():
    t = Turning("train_acc", "none", gate_acc=99.0, s1_min_step=5)
    fired = [t.on_batch(s, 100.0, 0.0) for s in range(1, 8)]
    assert fired.index(True) == 4 and t.s1 == 5                       # gate open at once, but step >= 5


def test_s2_hold():
    t = Turning("none", "val_acc", s2_acc=95, s2_hold=100)
    row = {"val_acc": 96.0}
    assert not t.on_eval(10, row, 0) and not t.on_eval(50, row, 0)
    assert not t.on_eval(60, {"val_acc": 90.0}, 0)                     # drop resets the hold
    assert not t.on_eval(70, row, 0) and not t.on_eval(150, row, 0) and t.on_eval(170, row, 0)


# baselines
def test_critical_window_and_embeddings():
    w = B.CriticalWindow(1.0, 100, 50)
    assert [w.weight_decay(s) for s in (99, 100, 149, 150)] == [0.0, 1.0, 1.0, 0.0]
    m = DecoderTransformer(20, 16, 1, 2, seq_len=4)
    groups = B.param_groups(m, exclude_embeddings=True)
    emb = B.embedding_ids(m)
    assert all(id(p) in emb for p in groups[1]["params"]) and groups[1]["weight_decay"] == 0.0


def test_cv_kappa_rule_and_cap():
    c = B.CvWeightDecay("kappa", base=0.1, kappa=5.0, alpha=0.9)
    c.update(1.0, True)
    assert c.update(3.0, True) == pytest.approx(0.1 + 5 * 0.1 * 2.0)
    capped = B.CvWeightDecay("kappa", base=0.1, kappa=5.0, wd_max=0.5)
    capped.update(0.0, True)
    assert capped.update(100.0, True) == 0.5


def test_grokfast_ema_recurrence():
    m = MLP([2, 2])
    state = None
    for g in (1.0, 3.0):
        for p in m.parameters():
            p.grad = torch.full_like(p, g)
        state = B.gradfilter_ema(m, state, 0.5, 2.0)
    p = next(m.parameters())
    assert torch.allclose(p.grad, torch.full_like(p, 3.0 + 2.0 * 2.0))   # ema = 0.5*1 + 0.5*3 = 2


def test_cpr_constrains_norm():
    m = MLP([4, 8, 2])
    c = B.CPR(m, kappa="init")
    with torch.no_grad():
        for p in m.parameters():
            p.mul_(1.5)
    c.after_step(1)
    assert c.lam[0] > 0 and len(c.params) == 2
