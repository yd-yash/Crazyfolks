"""COLD'26 Day 4 - Full Integration: Trajectory Tracking + Consensus + Collision Avoidance + Robustness.

Combines:
- Task 1: Displacement-based Laplacian consensus on a fault-tolerant graph (ring)
- Task 2: Virtual leader trajectory tracking (figure-eight) with feedforward, gust, and failure
- Task 3: Hungarian slot assignment + pairwise repulsion + sideways nudge collision avoidance
"""
from __future__ import annotations

import itertools
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "Task_1"))
sys.path.insert(0, os.path.join(ROOT_DIR, "Task_2"))
sys.path.insert(0, os.path.join(ROOT_DIR, "Task_3"))

from common import N, H, GRAPHS, neighbours, random_start
from day1_team2_simulator import euler_step
from day2_team2_robustness import gust, neighbours_without
from day3_collision_avoidance import assign_slots, repulsion_control

DT = 0.01
T_END = 24.0


def figure_eight_leader(t: float, period: float = 24.0, rx: float = 1.2, ry: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    """Smooth figure-eight trajectory p0(t) and velocity p0_dot(t)."""
    w = 2.0 * np.pi / period
    p0 = np.array([rx * np.sin(w * t), ry * np.sin(2.0 * w * t)])
    p0_dot = np.array([rx * w * np.cos(w * t), 2.0 * ry * w * np.cos(2.0 * w * t)])
    return p0, p0_dot


def full_swarm_control(
    p: np.ndarray,
    t: float,
    nbrs: list[list[int]],
    b: np.ndarray,
    leader_fn=figure_eight_leader,
    offsets: np.ndarray = H,
    k: float = 1.5,
    k0: float = 1.5,
    feedforward: bool = True,
    r_s: float = 0.5,
    k_r: float = 8.0,
    nudge: float = 3.0,
    v_max: float = 1.5,
    active_drones: list[int] | None = None,
) -> np.ndarray:
    """Combined leader + consensus + collision-avoidance velocity controller."""
    p0, p0_dot = leader_fn(t)
    n = len(p)
    if active_drones is None:
        active_drones = list(range(n))
    active_set = set(active_drones)

    u = np.zeros_like(p, dtype=float)
    for i in active_drones:
        if feedforward:
            u[i] += p0_dot
        for j in nbrs[i]:
            u[i] += k * ((p[j] - p[i]) - (offsets[j] - offsets[i]))
        u[i] -= k0 * b[i] * (p[i] - p0 - offsets[i])

    # Pairwise repulsion only among active flying drones
    if len(active_drones) > 1 and (k_r > 0.0 or nudge != 0.0):
        u_rep_active = repulsion_control(p[active_drones], r_s=r_s, k_r=k_r, nudge=nudge)
        for idx, drone_i in enumerate(active_drones):
            u[drone_i] += u_rep_active[idx]

    if v_max is not None:
        for i in active_drones:
            spd = float(np.linalg.norm(u[i]))
            if spd > v_max:
                u[i] *= v_max / spd

    for i in range(n):
        if i not in active_set:
            u[i] = 0.0
    return u


def metrics_among(p: np.ndarray, active: list[int], offsets: np.ndarray, p0: np.ndarray) -> tuple[float, float, float]:
    """Return (cable_error, centre_to_leader_err, min_pair_dist) among active drones."""
    cab = max(
        abs(np.linalg.norm(p[i] - p[j]) - np.linalg.norm(offsets[i] - offsets[j]))
        for i, j in itertools.combinations(active, 2)
    )
    d_min = min(np.linalg.norm(p[i] - p[j]) for i, j in itertools.combinations(active, 2))
    centre = (p[active] - offsets[active]).mean(axis=0)
    lead_err = float(np.linalg.norm(centre - p0))
    return float(cab), lead_err, float(d_min)


def run_task4_kinematic():
    edges = GRAPHS["ring"]
    b = np.array([1.0, 0.0, 1.0, 0.0])  # Drones 1 & 3 see the leader for redundancy
    p_init = random_start(1, spread=1.5)
    perm, assigned_H = assign_slots(p_init, H)

    t_gust, gust_drone, gust_vec = 6.0, 2, (0.0, 0.35)
    t_fail, fail_drone = 12.0, 0

    nbrs = neighbours(edges)
    failed = None
    p = p_init.copy()

    ts, ps, working = [0.0], [p.copy()], [list(range(N))]
    for m in range(int(round(T_END / DT))):
        t = m * DT
        if abs(t - t_gust) < 1e-9:
            p = gust(p, gust_drone, gust_vec)
        if failed is None and t >= t_fail - 1e-12:
            failed = fail_drone
            nbrs = neighbours_without(edges, failed)
            b[failed] = 0.0
        active = [i for i in range(N) if i != failed]
        u = full_swarm_control(p, t, nbrs, b, offsets=assigned_H, active_drones=active)
        p = euler_step(p, u, DT)
        ts.append((m + 1) * DT)
        ps.append(p.copy())
        working.append([i for i in range(N) if i != failed])

    ts = np.array(ts)
    ps = np.array(ps)
    cabs, leads, dmins = [], [], []
    for t, p_frame, wk in zip(ts, ps, working):
        c, l, d = metrics_among(p_frame, wk, assigned_H, figure_eight_leader(t)[0])
        cabs.append(c)
        leads.append(l)
        dmins.append(d)
    cabs, leads, dmins = np.array(cabs), np.array(leads), np.array(dmins)

    print(f"Task 4 Kinematic (ring, b=[1,0,1,0], Hungarian perm={perm.tolist()}, gust@6s, fail1@12s):")
    print(f"  Global min separation d_min: {dmins.min():.3f} m")
    print(f"  Final cable error:           {cabs[-1]:.5f} m")
    print(f"  Final leader tracking error: {leads[-1]:.5f} m")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    path = np.array([figure_eight_leader(t)[0] for t in ts])
    axes[0].plot(path[:, 0], path[:, 1], "k--", lw=1, label="leader (figure-8)")
    for i in range(N):
        axes[0].plot(ps[:, i, 0], ps[:, i, 1], lw=1.1, label=f"drone {i + 1}")
        axes[0].plot(*ps[0, i], "o", ms=5, color=f"C{i}")
    axes[0].set(title="Task 4: Integrated Trajectory Tracking", xlabel="x [m]", ylabel="y [m]", xlim=(-2.0, 2.0), ylim=(-1.6, 1.6), aspect="equal")
    axes[0].legend(frameon=False, fontsize=8)

    axes[1].semilogy(ts, np.clip(cabs, 1e-6, None), label="cable error [m]")
    axes[1].semilogy(ts, np.clip(leads, 1e-6, None), label="leader tracking error [m]")
    axes[1].plot(ts, dmins, "--", lw=1.2, label="min pair distance [m]")
    for tv, lab in [(t_gust, "gust"), (t_fail, "failure")]:
        axes[1].axvline(tv, color="gray", ls=":", lw=1)
        axes[1].text(tv, 1.5, lab, rotation=90, va="top", fontsize=8)
    axes[1].set(title="Task 4: Errors & Separation", xlabel="time [s]", ylim=(1e-4, 3.0))
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend(frameon=False, fontsize=8)

    fig.tight_layout()
    out_path = os.path.join(os.path.dirname(__file__), "day4_integrated.png")
    fig.savefig(out_path, dpi=120)
    print(f"  Saved plot to {out_path}")


if __name__ == "__main__":
    run_task4_kinematic()
