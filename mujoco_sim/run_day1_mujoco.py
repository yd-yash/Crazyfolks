"""Run Task 1 formation control in 3D MuJoCo (Crazyflie 2.1 Brushless) vs. kinematic Day 1 model."""
from __future__ import annotations

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "Task_1"))
sys.path.insert(0, ROOT_DIR)

from common import H, GRAPHS, neighbours, random_start, formation_error, cable_error
from day1_team2_simulator import simulate, formation_control, time_below
from mujoco_sim.cf21_brushless import CrazyflieSwarmSim


def run_comparison(graph_name: str = "ring", k: float = 1.0, seed: int = 1, t_end: float = 12.0, dt: float = 0.01):
    edges = GRAPHS[graph_name]
    nbrs = neighbours(edges)
    p0 = random_start(seed)

    # Track A: Idealized 2D kinematic simulator
    ts_kin, ps_kin = simulate(lambda p: formation_control(p, nbrs, k), p0, t_end, dt)
    err_kin = np.array([formation_error(p) for p in ps_kin])

    # Track B: High-fidelity 3D MuJoCo Crazyflie 2.1 Brushless
    sim = CrazyflieSwarmSim(p0, z_init=1.0, sim_dt=0.002)
    n_steps = int(round(t_end / dt))
    ts_mj = [0.0]
    ps_mj = [sim.get_positions_3d()]
    for m in range(n_steps):
        p_xy = ps_mj[-1][:, :2]
        v_cmd = np.clip(formation_control(p_xy, nbrs, k), -1.5, 1.5)
        sim.step_outer(v_cmd, outer_dt=dt, z_des=1.0)
        ts_mj.append((m + 1) * dt)
        ps_mj.append(sim.get_positions_3d())

    ts_mj = np.array(ts_mj)
    ps_mj = np.array(ps_mj)
    err_mj = np.array([formation_error(p[:, :2]) for p in ps_mj])
    cab_mj = np.array([cable_error(p[:, :2]) for p in ps_mj])
    z_err_max = np.max(np.abs(ps_mj[:, :, 2] - 1.0))

    t1_kin = time_below(ts_kin, err_kin, 1e-3)
    t1_mj = time_below(ts_mj, err_mj, 1e-2)

    print(f"Graph={graph_name}, k={k}, seed={seed}")
    print(f"  Kinematic final form_err: {err_kin[-1]:.6f} m (time < 1 mm: {t1_kin:.2f} s)")
    print(f"  MuJoCo    final form_err: {err_mj[-1]:.6f} m, cable_err: {cab_mj[-1]:.6f} m")
    print(f"  MuJoCo    max |z - 1.0|:  {z_err_max:.4f} m, time < 1 cm: {t1_mj if t1_mj is not None else 'N/A'}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for i in range(4):
        axes[0].plot(ps_mj[:, i, 0], ps_mj[:, i, 1], lw=1.2, label=f"CF {i+1}")
        axes[0].plot(ps_mj[0, i, 0], ps_mj[0, i, 1], "o", ms=5, color=f"C{i}")
        axes[0].plot(ps_mj[-1, i, 0], ps_mj[-1, i, 1], "s", ms=6, mfc="none", color=f"C{i}")
    axes[0].set(title=f"MuJoCo CF2.1 Brushless ({graph_name}, k={k})", xlabel="x [m]", ylabel="y [m]", xlim=(-2, 2), ylim=(-2, 2), aspect="equal")
    axes[0].legend(frameon=False, fontsize=8)

    axes[1].semilogy(ts_kin, np.clip(err_kin, 1e-6, None), "--", label="Kinematic (2D)")
    axes[1].semilogy(ts_mj, np.clip(err_mj, 1e-6, None), label="MuJoCo CF2.1 Brushless (3D)")
    axes[1].set(title="Formation error comparison", xlabel="time [s]", ylabel="formation error [m]", ylim=(1e-5, 10))
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend(frameon=False)
    fig.tight_layout()
    out_path = os.path.join(os.path.dirname(__file__), "day1_mujoco_formation.png")
    fig.savefig(out_path, dpi=120)
    print(f"  Saved plot to {out_path}")


if __name__ == "__main__":
    run_comparison()
