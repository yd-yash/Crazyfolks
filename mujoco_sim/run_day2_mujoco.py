"""Run Task 2 Day 2 Joint J1 (virtual leader carry + wind gust + drone failure) in 3D MuJoCo."""
from __future__ import annotations

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "Task_2"))
sys.path.insert(0, os.path.join(ROOT_DIR, "Task_1"))
sys.path.insert(0, ROOT_DIR)

from common import N, H, GRAPHS, neighbours
from day2_team1_leader import A, B, DT, leader_path, leader_control
from day2_team2_robustness import neighbours_without
from day2_joint import cable_error_among, carry_with_events, summary
from mujoco_sim.cf21_brushless import CrazyflieSwarmSim


def run_j1_mujoco(t_end: float = 30.0):
    edges = GRAPHS["ring"]
    b_init = [1, 0, 0, 0]
    t_gust = 5.0
    gust_dur = 0.25
    gust_force = np.array([0.0, 0.14, 0.0])  # 0.14 N lateral wind burst for 0.25 s on drone 3
    t_fail = 9.0
    failed_drone = 0  # drone 1 (index 0)

    # Track A: Kinematic J1
    ts_kin, ps_kin, work_kin = carry_with_events(
        edges, b_init, gusts=[(t_gust, 2, (0.0, 0.3))], failure=(t_fail, failed_drone), feedforward=True, t_end=t_end
    )
    cab_kin, off_kin, to_b_kin = summary(ts_kin, ps_kin, work_kin)

    # Track B: MuJoCo 3D J1
    p_init = A + H
    sim = CrazyflieSwarmSim(p_init, z_init=1.0, sim_dt=0.002)
    b = np.array(b_init, dtype=float)
    nbrs = neighbours(edges)
    failed = None

    n_steps = int(round(t_end / DT))
    ts_mj = [0.0]
    ps_mj = [sim.get_positions_3d()]
    working = [list(range(N))]

    for m in range(n_steps):
        t = m * DT
        if t_gust <= t < t_gust + gust_dur:
            sim.set_wind_gust(2, gust_force)
        else:
            sim.clear_wind_gusts()

        if failed is None and t >= t_fail - 1e-12:
            failed = failed_drone
            sim.fail_drone(failed)
            nbrs = neighbours_without(edges, failed)
            b[failed] = 0.0

        p_xy = ps_mj[-1][:, :2]
        u = np.clip(leader_control(p_xy, t, nbrs, b, feedforward=True), -1.5, 1.5)
        if failed is not None:
            u[failed] = 0.0
        sim.step_outer(u, outer_dt=DT, z_des=1.0)

        ts_mj.append((m + 1) * DT)
        ps_mj.append(sim.get_positions_3d())
        working.append([i for i in range(N) if i != failed])

    ts_mj = np.array(ts_mj)
    ps_mj = np.array(ps_mj)
    cab_mj = np.array([cable_error_among(p[:, :2], w) for p, w in zip(ps_mj, working)])
    off_mj = np.array([np.linalg.norm((p[w, :2] - H[w]).mean(axis=0) - leader_path(t)[0])
                       for t, p, w in zip(ts_mj, ps_mj, working)])
    final_centre_mj = (ps_mj[-1][working[-1], :2] - H[working[-1]]).mean(axis=0)
    to_b_mj = np.linalg.norm(final_centre_mj - B)

    print("Day 2 J1 Comparison (ring, only drone 1 sees leader, gust on drone 3 at 5 s, drone 1 fails at 9 s):")
    print(f"  Kinematic: max_cab={cab_kin.max():.3f} m, final_cab={cab_kin[-1]:.4f} m, final centre->B={to_b_kin:.3f} m")
    print(f"  MuJoCo:    max_cab={cab_mj.max():.3f} m, final_cab={cab_mj[-1]:.4f} m, final centre->B={to_b_mj:.3f} m")
    print(f"  MuJoCo:    failed drone 1 final pos=({ps_mj[-1, 0, 0]:.2f}, {ps_mj[-1, 0, 1]:.2f}, z={ps_mj[-1, 0, 2]:.2f}) m")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    path = np.array([leader_path(t)[0] for t in ts_mj])
    ax[0].plot(path[:, 0], path[:, 1], "k--", lw=1, label="leader")
    for i in range(N):
        ax[0].plot(ps_mj[:, i, 0], ps_mj[:, i, 1], lw=1.2, label=f"CF {i + 1}")
    ax[0].set(title="MuJoCo Day 2 J1: 2D paths", xlim=(-2, 2), ylim=(-2, 2), aspect="equal")
    ax[0].legend(frameon=False, fontsize=8)

    ax[1].semilogy(ts_kin, np.clip(cab_kin, 1e-6, None), "--", label="Kinematic cable err")
    ax[1].semilogy(ts_mj, np.clip(cab_mj, 1e-6, None), label="MuJoCo cable err")
    ax[1].semilogy(ts_mj, np.clip(off_mj, 1e-6, None), label="MuJoCo centre->leader")
    for tv, lab in [(t_gust, "gust"), (t_fail, "failure")]:
        ax[1].axvline(tv, color="gray", ls=":", lw=1)
        ax[1].text(tv, 0.5, lab, rotation=90, va="top", fontsize=8)
    ax[1].set(xlabel="time [s]", ylabel="[m]", title="MuJoCo Day 2 J1: errors", ylim=(1e-5, 3))
    ax[1].grid(True, which="both", alpha=0.3)
    ax[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out_path = os.path.join(os.path.dirname(__file__), "day2_mujoco_J1.png")
    fig.savefig(out_path, dpi=120)
    print(f"  Saved plot to {out_path}")


if __name__ == "__main__":
    run_j1_mujoco()
