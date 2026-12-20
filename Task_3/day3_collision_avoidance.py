"""COLD'26 Day 3 - Collision Avoidance with Formation Control.

Implements Prerequisite Reading Part 5 & Part 3 (slot assignment):
- Pairwise soft repulsion within safety radius r_s
- Sideways nudge to break symmetric deadlocks
- Hungarian slot assignment (minimizing squared travel distance)
- Closest-approach metric d_min
"""
from __future__ import annotations

import itertools
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "Task_1"))

from common import H, GRAPHS, neighbours, random_start, formation_error
from day1_team2_simulator import simulate, formation_control, time_below

DT = 0.01
T_END = 15.0


def closest_approach(ps: np.ndarray) -> tuple[float, np.ndarray]:
    """Return (d_min, min_dist_per_step) across all pairs i != j."""
    n_steps, n_drones, _ = ps.shape
    min_per_step = np.full(n_steps, np.inf)
    for i, j in itertools.combinations(range(n_drones), 2):
        d = np.linalg.norm(ps[:, i] - ps[:, j], axis=1)
        min_per_step = np.minimum(min_per_step, d)
    return float(min_per_step.min()), min_per_step


def repulsion_control(
    p: np.ndarray,
    r_s: float = 0.5,
    k_r: float = 8.0,
    nudge: float = 0.0,
) -> np.ndarray:
    """Compute pairwise repulsion + optional sideways nudge for all drones within r_s.

    u_i^rep = sum_{j: d_ij < r_s} (r_s - d_ij) * [k_r * u_ij + nudge * R_90(u_ij)]
    where u_ij = (p_i - p_j) / d_ij and R_90([x, y]) = [y, -x] (turn right).
    """
    n = len(p)
    u_rep = np.zeros_like(p, dtype=float)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            diff = p[i] - p[j]
            d = float(np.linalg.norm(diff))
            if d < r_s:
                if d < 1e-6:
                    unit = np.array([1.0, 0.0])
                else:
                    unit = diff / d
                perp = np.array([unit[1], -unit[0]])  # 90 deg clockwise (sideways nudge)
                mag = r_s - d
                u_rep[i] += mag * (k_r * unit + nudge * perp)
    return u_rep


def formation_avoidance_control(
    p: np.ndarray,
    nbrs: list[list[int]],
    k: float = 1.0,
    offsets: np.ndarray = H,
    r_s: float = 0.5,
    k_r: float = 8.0,
    nudge: float = 3.0,
    v_max: float = 1.5,
) -> np.ndarray:
    """Formation consensus law + pairwise collision avoidance, capped at v_max."""
    u = formation_control(p, nbrs, k, offsets=offsets)
    if k_r > 0.0 or nudge != 0.0:
        u = u + repulsion_control(p, r_s=r_s, k_r=k_r, nudge=nudge)
    if v_max is not None:
        speeds = np.linalg.norm(u, axis=1, keepdims=True)
        scale = np.minimum(1.0, v_max / np.maximum(speeds, 1e-12))
        u = u * scale
    return u


def assign_slots(p_init: np.ndarray, offsets: np.ndarray = H) -> tuple[np.ndarray, np.ndarray]:
    """Optimal one-to-one slot assignment minimizing sum_i ||p_i - (mean(p) + h_sigma(i))||^2."""
    slots = p_init.mean(axis=0) + offsets
    cost = np.sum((p_init[:, None, :] - slots[None, :, :]) ** 2, axis=2)
    row_ind, col_ind = linear_sum_assignment(cost)
    perm = np.zeros(len(p_init), dtype=int)
    perm[row_ind] = col_ind
    return perm, offsets[perm]


def run_experiments():
    nbrs = neighbours(GRAPHS["ring"])
    p_swap = -H  # Opposite-corner swap on a 1 m square

    cases = [
        ("No avoidance", dict(k_r=0.0, nudge=0.0)),
        ("Repulsion only", dict(k_r=8.0, nudge=0.0)),
        ("Repulsion + nudge", dict(k_r=8.0, nudge=3.0)),
    ]

    print("Task 3: Opposite-corner swap on 1 m square (ring, r_s=0.5 m)")
    print(f"{'Case':<22}{'d_min [m]':>11}{'final err [m]':>16}{'time < 1 mm [s]':>17}")

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.0))
    ts_ref = None
    for idx, (label, kw) in enumerate(cases):
        ts, ps = simulate(
            lambda p, kw=kw: formation_avoidance_control(p, nbrs, k=1.0, r_s=0.5, **kw),
            p_swap,
            T_END,
            DT,
        )
        ts_ref = ts
        d_min, d_curve = closest_approach(ps)
        err = np.array([formation_error(p) for p in ps])
        t_conv = time_below(ts, err, 1e-3)
        t_str = f"{t_conv:.2f}" if t_conv is not None else "deadlock/N/A"
        print(f"{label:<22}{d_min:>11.3f}{err[-1]:>16.4f}{t_str:>17}")

        ax = axes[idx]
        for i in range(4):
            ax.plot(ps[:, i, 0], ps[:, i, 1], lw=1.2)
            ax.plot(*ps[0, i], "o", ms=5, color=f"C{i}")
            ax.plot(*ps[-1, i], "s", ms=6, mfc="none", color=f"C{i}")
        ax.set(title=label, xlim=(-0.9, 0.9), ylim=(-0.9, 0.9), aspect="equal", xlabel="x [m]", ylabel="y [m]")

        ls = ":" if idx == 0 else ("--" if idx == 1 else "-")
        axes[3].plot(ts, d_curve, ls=ls, lw=1.5, label=label)

    axes[3].axhline(0.5, color="gray", ls=":", lw=1, label="safety radius")
    axes[3].set(title="Closest pair distance", xlabel="time [s]", ylabel="d_min(t) [m]", ylim=(0, 1.1))
    axes[3].legend(frameon=False, fontsize=8)
    axes[3].grid(True, alpha=0.3)

    # Also test Hungarian slot assignment on random_start(1)
    p_rand = random_start(1)
    perm, assigned_H = assign_slots(p_rand, H)
    _, ps_no_assign = simulate(
        lambda p: formation_avoidance_control(p, nbrs, k=1.0, offsets=H, r_s=0.5, k_r=8.0, nudge=3.0),
        p_rand,
        T_END,
        DT,
    )
    _, ps_assign = simulate(
        lambda p: formation_avoidance_control(p, nbrs, k=1.0, offsets=assigned_H, r_s=0.5, k_r=8.0, nudge=3.0),
        p_rand,
        T_END,
        DT,
    )
    print(f"\nRandom start (seed=1) Hungarian assignment perm={perm.tolist()}:")
    print(f"  Without assignment: d_min={closest_approach(ps_no_assign)[0]:.3f} m")
    print(f"  With assignment:    d_min={closest_approach(ps_assign)[0]:.3f} m")

    fig.tight_layout()
    out_path = os.path.join(os.path.dirname(__file__), "day3_collision_avoidance.png")
    fig.savefig(out_path, dpi=120)
    print(f"\nSaved plot to {out_path}")


if __name__ == "__main__":
    run_experiments()
