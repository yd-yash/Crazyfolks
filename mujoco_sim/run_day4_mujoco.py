"""Run Task 4 (full integration: figure-8 tracking + consensus + avoidance + gust + failure) in 3D MuJoCo."""
from __future__ import annotations

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "Task_1"))
sys.path.insert(0, os.path.join(ROOT_DIR, "Task_2"))
sys.path.insert(0, os.path.join(ROOT_DIR, "Task_3"))
sys.path.insert(0, os.path.join(ROOT_DIR, "Task_4"))
sys.path.insert(0, ROOT_DIR)

from common import N, H, GRAPHS, neighbours, random_start
from day2_team2_robustness import neighbours_without
from day3_collision_avoidance import assign_slots
from day4_integrated import DT, T_END, figure_eight_leader, full_swarm_control, metrics_among
from mujoco_sim.cf21_brushless import CrazyflieSwarmSim


def run_day4_mujoco():
    edges = GRAPHS["ring"]
    b = np.array([1.0, 0.0, 1.0, 0.0])
    p_init = random_start(1, spread=1.5)
    perm, assigned_H = assign_slots(p_init, H)

    sim = CrazyflieSwarmSim(p_init, z_init=1.0, sim_dt=0.002)
    nbrs = neighbours(edges)
    failed = None

    t_gust, gust_dur, gust_force = 6.0, 0.25, np.array([0.0, 0.16, 0.0])
    t_fail, fail_drone = 12.0, 0

    n_steps = int(round(T_END / DT))
    ts = [0.0]
    ps_3d = [sim.get_positions_3d()]
    working = [list(range(N))]

    for m in range(n_steps):
        t = m * DT
        if t_gust <= t < t_gust + gust_dur:
            sim.set_wind_gust(2, gust_force)
        else:
            sim.clear_wind_gusts()

        if failed is None and t >= t_fail - 1e-12:
            failed = fail_drone
            sim.fail_drone(failed)
            nbrs = neighbours_without(edges, failed)
            b[failed] = 0.0

        active = [i for i in range(N) if i != failed]
        p_xy = ps_3d[-1][:, :2]
        u = full_swarm_control(
            p_xy,
            t,
            nbrs,
            b,
            leader_fn=figure_eight_leader,
            offsets=assigned_H,
            k=1.5,
            k0=1.5,
            feedforward=True,
            r_s=0.70,
            k_r=12.0,
            nudge=6.0,
            v_max=1.2,
            active_drones=active,
        )
        sim.step_outer(u, outer_dt=DT, z_des=1.0)
        ts.append((m + 1) * DT)
        ps_3d.append(sim.get_positions_3d())
        working.append([i for i in range(N) if i != failed])

    ts = np.array(ts)
    ps_3d = np.array(ps_3d)
    cabs, leads, dmins = [], [], []
    for t, p_frame, wk in zip(ts, ps_3d, working):
        c, l, d = metrics_among(p_frame[:, :2], wk, assigned_H, figure_eight_leader(t)[0])
        cabs.append(c)
        leads.append(l)
        dmins.append(d)
    cabs, leads, dmins = np.array(cabs), np.array(leads), np.array(dmins)

    print(f"MuJoCo Day 4 (CF2.1 Brushless, ring, b=[1,0,1,0], perm={perm.tolist()}, gust@6s, fail1@12s):")
    print(f"  Global min separation d_min: {dmins.min():.3f} m")
    print(f"  Final cable error:           {cabs[-1]:.5f} m")
    print(f"  Final leader tracking error: {leads[-1]:.5f} m")
    print(f"  Failed CF1 final z:          {ps_3d[-1, 0, 2]:.2f} m")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    path = np.array([figure_eight_leader(t)[0] for t in ts])
    axes[0].plot(path[:, 0], path[:, 1], "k--", lw=1, label="leader (figure-8)")
    for i in range(N):
        axes[0].plot(ps_3d[:, i, 0], ps_3d[:, i, 1], lw=1.1, label=f"CF {i + 1}")
        axes[0].plot(ps_3d[0, i, 0], ps_3d[0, i, 1], "o", ms=5, color=f"C{i}")
    axes[0].set(title="MuJoCo Day 4: Integrated 3D Swarm", xlabel="x [m]", ylabel="y [m]", xlim=(-2.0, 2.0), ylim=(-1.6, 1.6), aspect="equal")
    axes[0].legend(frameon=False, fontsize=8)

    axes[1].semilogy(ts, np.clip(cabs, 1e-6, None), label="cable error [m]")
    axes[1].semilogy(ts, np.clip(leads, 1e-6, None), label="leader tracking error [m]")
    axes[1].plot(ts, dmins, "--", lw=1.2, label="min pair distance [m]")
    for tv, lab in [(t_gust, "gust"), (t_fail, "failure")]:
        axes[1].axvline(tv, color="gray", ls=":", lw=1)
        axes[1].text(tv, 1.5, lab, rotation=90, va="top", fontsize=8)
    axes[1].set(title="MuJoCo Day 4: Errors & Separation", xlabel="time [s]", ylim=(1e-4, 3.0))
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend(frameon=False, fontsize=8)

    fig.tight_layout()
    out_path = os.path.join(os.path.dirname(__file__), "day4_mujoco_integrated.png")
    fig.savefig(out_path, dpi=120)
    print(f"  Saved plot to {out_path}")


if __name__ == "__main__":
    run_day4_mujoco()
