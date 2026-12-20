"""Run Task 3 Mission (TASK_DAY3.pdf) in MuJoCo using the exact `mission_controller` from `Task_3/day3_mission.py`,
and compare Kinematic vs. MuJoCo vs. Real Hardware (`141156/day3_flight_mission_141156.csv`).
"""
from __future__ import annotations

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "Task_1"))
sys.path.insert(0, os.path.join(ROOT_DIR, "Task_2"))
sys.path.insert(0, os.path.join(ROOT_DIR, "Task_3"))
sys.path.insert(0, ROOT_DIR)

from common import N, H, GRAPHS, neighbours, cable_error
from day3_mission import DT, T_TOTAL, VMAX, mission_leader, mission_controller, run_mission, metrics
from mujoco_sim.cf21_brushless import CrazyflieSwarmSim


def load_hardware_csv(csv_path: str):
    data = np.genfromtxt(csv_path, delimiter=",", names=True)
    ts_hw = data["t"]
    ps_hw = np.zeros((len(ts_hw), N, 2))
    for i in range(N):
        ps_hw[:, i, 0] = data[f"real{i+1}_x"]
        ps_hw[:, i, 1] = data[f"real{i+1}_y"]
    return ts_hw, ps_hw


def run_comparison():
    hw_csv = os.path.join(ROOT_DIR, "hardware", "flight_logs", "141156", "day3_flight_mission_141156.csv")
    ts_hw, ps_hw = load_hardware_csv(hw_csv)
    p_init = ps_hw[0].copy()

    # 1. Kinematic (exact Task_3/day3_mission.py)
    ts_kin, ps_kin, us_kin = run_mission(p_init, vmax=VMAX, dt=DT)
    m_kin = metrics(ts_kin, ps_kin, us_kin)

    # 2. MuJoCo 3D (using exact mission_controller from Task_3/day3_mission.py)
    nbrs = neighbours(GRAPHS["ring"])
    b = np.ones(N, dtype=float)
    sim = CrazyflieSwarmSim(p_init, z_init=0.5, sim_dt=0.002)
    n_steps = int(round(T_TOTAL / DT))
    ts_mj = [0.0]
    ps_mj = [sim.get_positions_3d()[:, :2]]
    for m in range(n_steps):
        t = m * DT
        p_xy = ps_mj[-1]
        u = mission_controller(p_xy, t, nbrs, b, vmax=VMAX)
        sim.step_outer(u, outer_dt=DT, z_des=0.5)
        ts_mj.append((m + 1) * DT)
        ps_mj.append(sim.get_positions_3d()[:, :2])
    ts_mj = np.array(ts_mj)
    ps_mj = np.array(ps_mj)

    cab_kin = np.array([cable_error(p) for p in ps_kin])
    cab_mj = np.array([cable_error(p) for p in ps_mj])
    cab_hw = np.array([cable_error(p) for p in ps_hw])

    lag_kin = np.array([np.linalg.norm((p - H).mean(axis=0) - mission_leader(t)[0]) for t, p in zip(ts_kin, ps_kin)])
    lag_mj = np.array([np.linalg.norm((p - H).mean(axis=0) - mission_leader(t)[0]) for t, p in zip(ts_mj, ps_mj)])
    lag_hw = np.array([np.linalg.norm((p - H).mean(axis=0) - mission_leader(t)[0]) for t, p in zip(ts_hw, ps_hw)])

    print("Day 3 Mission Comparison (same start as hardware 141156):")
    print(f"  Kinematic: final_cab={m_kin['final_cab']:.4f} m, max_lag={m_kin['max_lag']:.3f} m")
    print(f"  MuJoCo:    final_cab={cab_mj[-1]:.4f} m, max_lag={lag_mj.max():.3f} m")
    print(f"  Hardware:  final_cab={cab_hw[-1]:.4f} m, max_lag={lag_hw.max():.3f} m")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    path = np.array([mission_leader(t)[0] for t in ts_kin])
    axes[0].plot(path[:, 0], path[:, 1], "k--", lw=1, label="leader")
    for i in range(N):
        axes[0].plot(ps_mj[:, i, 0], ps_mj[:, i, 1], lw=1.2, color=f"C{i}", label=f"MuJoCo CF{i+1}")
        axes[0].plot(ps_hw[:, i, 0], ps_hw[:, i, 1], ":", lw=1.2, color=f"C{i}", alpha=0.8)
    axes[0].set(title="Paths: MuJoCo (solid) vs Hardware (dotted)", xlabel="x [m]", ylabel="y [m]", xlim=(-2, 2), ylim=(-2, 2), aspect="equal")
    axes[0].legend(frameon=False, fontsize=7, ncol=2)

    axes[1].semilogy(ts_kin, np.clip(cab_kin, 1e-4, None), "--", label="Kinematic")
    axes[1].semilogy(ts_mj, np.clip(cab_mj, 1e-4, None), label="MuJoCo 3D")
    axes[1].semilogy(ts_hw, np.clip(cab_hw, 1e-4, None), label="Hardware (141156)")
    axes[1].set(title="Cable Error Comparison", xlabel="time [s]", ylabel="cable error [m]", ylim=(1e-4, 1.5))
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend(frameon=False, fontsize=8)

    axes[2].plot(ts_kin, lag_kin, "--", label="Kinematic")
    axes[2].plot(ts_mj, lag_mj, label="MuJoCo 3D")
    axes[2].plot(ts_hw, lag_hw, label="Hardware (141156)")
    axes[2].set(title="Centre-to-Leader Lag Comparison", xlabel="time [s]", ylabel="lag [m]", ylim=(0, 0.6))
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(frameon=False, fontsize=8)

    fig.tight_layout()
    out_path = os.path.join(os.path.dirname(__file__), "day3_sim_vs_mujoco_vs_hardware.png")
    fig.savefig(out_path, dpi=120)
    print(f"  Saved 3-way comparison plot to {out_path}")


if __name__ == "__main__":
    run_comparison()
