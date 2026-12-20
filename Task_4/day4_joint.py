"""COLD'26 Day 4 - Joint step: assembling with late information (TASK_DAY4.pdf)."""
from __future__ import annotations

import os
import sys
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "Task_1"))
sys.path.insert(0, os.path.join(ROOT_DIR, "Task_4"))

from common import GRAPHS, neighbours, random_start
from day1_team2_simulator import euler_step, formation_control
from day4_team2_assembly import RS, KR, KS, R_HIT, closest_distance, repulsion, corner_offsets

DT = 0.01
TAU = 0.1


def assemble_delayed(p_init, offsets, k=1.0, tau=TAU, repulsion_delayed=True, t_end=15.0):
    """Simulate delayed formation + repulsion (using delayed or current positions)."""
    nbrs = neighbours(GRAPHS["ring"])
    d_steps = int(round(tau / DT))
    history = [np.array(p_init, dtype=float, copy=True)]
    d_min = closest_distance(history[0])
    for _ in range(int(round(t_end / DT))):
        p_cur = history[-1]
        p_del = history[max(0, len(history) - 1 - d_steps)]
        u = formation_control(p_del, nbrs, k, offsets=offsets)
        u = u + repulsion(p_del if repulsion_delayed else p_cur, rs=RS, kr=KR, ks=KS)
        p_next = euler_step(p_cur, u, DT)
        history.append(p_next)
        d_min = min(d_min, closest_distance(p_next))
    return d_min


def run(k: float = 1.0):
    print(f"\nDay 4 Joint (tau=0.1 s, k={k}, 40 random starts):")
    print(f"{'Assignment':<18}{'Repulsion uses':<18}{'Collisions':>12}{'Worst d_min':>13}")
    for assign_lbl, assign in [("n -> corner n", "default"), ("Best (C4)", "best")]:
        for rep_lbl, rep_del in [("delayed", True), ("current", False)]:
            dmins = [
                assemble_delayed(random_start(seed), corner_offsets(random_start(seed), assign), k=k, repulsion_delayed=rep_del)
                for seed in range(1, 41)
            ]
            cols = sum(d < R_HIT for d in dmins)
            print(f"{assign_lbl:<18}{rep_lbl:<18}{cols:>12}{min(dmins):>13.3f}")


if __name__ == "__main__":
    run(1.0)
    run(3.0)
