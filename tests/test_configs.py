"""Every configured run (methods, Critical Windows, tuning, ablation, sensitivity) parses as train flags."""
import os
import re
import shlex
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import configs as C  # noqa: E402
from grokbench.train import parse_args  # noqa: E402


@pytest.mark.parametrize("task", list(C.TASKS))
def test_every_run_parses(task):
    for name, flags in C.all_methods(task).items():
        flags = re.sub(r"\{S1\*[\d.]+\}", "100", flags)
        a = parse_args(shlex.split(f"{C.train_task_flags(task)} {C.TASKS[task]['flags']} {flags}"))
        assert a.steps > 0, name


@pytest.mark.parametrize("task", list(C.TASKS))
def test_ablation_changes_png_wd(task):
    base = vars(parse_args(shlex.split(f"{C.train_task_flags(task)} {C.PNG[task]}")))
    for v in C.ablation(task):
        args = vars(parse_args(shlex.split(f"{C.train_task_flags(task)} {re.sub(r'{S1[^}]*}', '100', v.args)}")))
        assert args != base, v.key                    # every variant really changes something


def test_critical_windows_inside_budget():
    for task, t in C.TASKS.items():
        for k in C.cw_methods(task):
            if k != "cw_paper":
                start, length = (int(x[1:]) for x in k.split("_")[1:])
                assert start + length <= t["steps"], (task, k)
