"""Run Task 4 Delayed Assembly (TASK_DAY4.pdf) in MuJoCo using exact `formation_control`, `repulsion`, and `corner_offsets`."""
from __future__ import annotations

import os
import sys
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "Task_1"))
sys.path.insert(0, os.path.join(ROOT_DIR, "Task_4"))
sys.path.insert(0, ROOT_DIR)

from common import GRAPHS, neighbours, random_start, formation_error
from day1_team2_simulator import formation_control
from day4_team2_assembly import RS, KR, KS, closest_distance, repulsion, corner_offsets
from mujoco_sim.cf21_brushless import CrazyflieSwarmSim


def run_day4_delay_mujoco(tau: float = 0.1, k: float = 1.0, t_end: float = 15.0, dt: float = 0.01):
    p_init = random_start(1)
    offsets = corner_offsets(p_init, "best")
    nbrs = neighbours(GRAPHS["ring"])
    d_steps = int(round(tau / dt))

    sim = CrazyflieSwarmSim(p_init, z_init=1.0, sim_dt=0.002)
    history = [sim.get_positions_3d()[:, :2]]
    d_min = closest_distance(history[0])

    for _ in range(int(round(t_end / dt))):
        p_cur = history[-1]
        p_del = history[max(0, len(history) - 1 - d_steps)]
        u = formation_control(p_del, nbrs, k, offsets=offsets) + repulsion(p_cur, rs=RS, kr=KR, ks=KS)
        u = np.clip(u, -1.2, 1.2)
        sim.step_outer(u, outer_dt=dt, z_des=1.0)
        p_next = sim.get_positions_3d()[:, :2]
        history.append(p_next)
        d_min = min(d_min, closest_distance(p_next))

    print(f"MuJoCo Day 4 Delayed Assembly (tau={tau} s, k={k}, best assignment, current repulsion):")
    print(f"  d_min={d_min:.3f} m, final_form_err={formation_error(history[-1], offsets=offsets):.5f} m")


if __name__ == "__main__":
    run_day4_delay_mujoco()
