"""Run Task 3 collision avoidance + formation control in 3D MuJoCo (Crazyflie 2.1 Brushless)."""
from __future__ import annotations

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "Task_1"))
sys.path.insert(0, os.path.join(ROOT_DIR, "Task_3"))
sys.path.insert(0, ROOT_DIR)

from common import H, GRAPHS, neighbours, formation_error
from day1_team2_simulator import time_below
from day3_collision_avoidance import closest_approach, formation_avoidance_control
from mujoco_sim.cf21_brushless import CrazyflieSwarmSim


def run_day3_mujoco(t_end: float = 15.0, dt: float = 0.01):
    nbrs = neighbours(GRAPHS["ring"])
    p_swap = -H

    sim = CrazyflieSwarmSim(p_swap, z_init=1.0, sim_dt=0.002)
    n_steps = int(round(t_end / dt))
    ts = [0.0]
    ps_3d = [sim.get_positions_3d()]

    for m in range(n_steps):
        p_xy = ps_3d[-1][:, :2]
        v_cmd = formation_avoidance_control(
            p_xy, nbrs, k=1.0, offsets=H, r_s=0.70, k_r=12.0, nudge=6.0, v_max=1.0
        )
        sim.step_outer(v_cmd, outer_dt=dt, z_des=1.0)
        ts.append((m + 1) * dt)
        ps_3d.append(sim.get_positions_3d())

    ts = np.array(ts)
    ps_3d = np.array(ps_3d)
    d_min_2d, d_curve_2d = closest_approach(ps_3d[:, :, :2])
    err_2d = np.array([formation_error(p[:, :2]) for p in ps_3d])
    t_conv = time_below(ts, err_2d, 1e-2)

    print("MuJoCo Day 3 (Opposite-corner swap, ring, r_s=0.70 m, k_r=12.0, nudge=6.0, v_max=1.0):")
    print(f"  d_min (2D):          {d_min_2d:.3f} m")
    print(f"  final form_err (2D): {err_2d[-1]:.5f} m")
    print(f"  time < 1 cm:         {t_conv:.2f} s" if t_conv is not None else "  time < 1 cm: N/A")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
    for i in range(4):
        axes[0].plot(ps_3d[:, i, 0], ps_3d[:, i, 1], lw=1.2, label=f"CF {i + 1}")
        axes[0].plot(ps_3d[0, i, 0], ps_3d[0, i, 1], "o", ms=5, color=f"C{i}")
        axes[0].plot(ps_3d[-1, i, 0], ps_3d[-1, i, 1], "s", ms=6, mfc="none", color=f"C{i}")
    axes[0].set(title="MuJoCo CF2.1: Swap with repulsion + nudge", xlabel="x [m]", ylabel="y [m]", xlim=(-0.9, 0.9), ylim=(-0.9, 0.9), aspect="equal")
    axes[0].legend(frameon=False, fontsize=8)

    axes[1].plot(ts, d_curve_2d, lw=1.5, label="MuJoCo d_min(t)")
    axes[1].axhline(0.5, color="gray", ls=":", lw=1, label="safety radius (0.5 m)")
    axes[1].set(title="Closest pair distance in MuJoCo", xlabel="time [s]", ylabel="distance [m]", ylim=(0, 1.1))
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(frameon=False, fontsize=8)

    fig.tight_layout()
    out_path = os.path.join(os.path.dirname(__file__), "day3_mujoco_avoidance.png")
    fig.savefig(out_path, dpi=120)
    print(f"  Saved plot to {out_path}")


if __name__ == "__main__":
    run_day3_mujoco()
