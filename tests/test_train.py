"""Short training runs of every method, and the table helpers on their outputs."""
import json
import os

import pytest

from grokbench import results as R
from grokbench.train import parse_args, run

BASE = "--task algo --p 13 --steps 40 --eval_every 10 --device cpu"
METHODS = ["--method none", "--method ma --window 5", "--method ema", "--method window --win_start 5 --win_len 10",
           "--method cvadamw --cv_every 5", "--method cpr --cpr_ws 5", "--method normproj", "--orthograd",
           "--loss stablemax",
           "--method png_wd --auto_s1 train_acc --gate_acc 20 --auto_s2 val_acc --s2_acc 1 --wd_norm 8 "
           "--p2_wd 0.01,0.05 --p2_shape exp --p3_lr_scale 0.1"]


@pytest.mark.parametrize("flags", METHODS)
def test_method_runs(flags, tmp_path):
    s = run(parse_args(f"{BASE} {flags} --out_dir {tmp_path} --run_name r".split()))
    assert s["steps_run"] == 40
    for f in ("config.json", "metrics.csv", "summary.json"):
        assert os.path.exists(tmp_path / "r" / f)


def test_png_wd_records_turning_steps(tmp_path):
    flags = METHODS[-1]
    s = run(parse_args(f"{BASE} {flags} --out_dir {tmp_path} --run_name r".split()))
    ev = dict(s["turning_steps"]["auto_events"])
    assert "s1" in ev and s["turning_steps"]["s1"] == ev["s1"]


def test_dense_evaluation_schedule(tmp_path):
    run(parse_args(f"{BASE} --eval_dense_every 2 --eval_dense_until 10 --out_dir {tmp_path} --run_name r".split()))
    steps = R.read_metrics(tmp_path / "r" / "metrics.csv")["step"].tolist()
    assert steps == [1, 2, 4, 6, 8, 10, 20, 30, 40]


def test_regression_runs_and_thresholds(tmp_path):
    for seed in (1, 2):
        run(parse_args(f"--task mnist --synthetic --n_train 100 --n_val 50 --steps 30 --eval_every 10 --device cpu "
                       f"--seed {seed} --out_dir {tmp_path} --run_name mlp_baseline_s{seed}".split()))
    groups = R.load_groups([str(tmp_path)])
    thr = R.resolve_threshold(groups, rel=0.5, rel_ref="mlp_baseline")
    assert thr.metric == "val_acc" and thr.value > 0
    rs = R.runs_at(groups["mlp_baseline"], thr, grid=10)
    assert len(rs) == 2 and all(r["budget"] == 30 for r in rs)
    assert all(r["steps"] is None or r["steps"] % 10 == 0 for r in rs)
