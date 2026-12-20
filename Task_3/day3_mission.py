"""COLD'26 Day 3 - Part A: The Mission in Simulation (TASK_DAY3.pdf).

Implements:
- M1 mission_leader(t)
- M2 cap_speed(u, vmax)
- M3 mission_controller(p, t, nbrs, b)
- M4 run_mission(p_init)
- M5 metrics(ts, ps, us)
- M6 experiment_starts()
- M7 experiment_vmax()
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

from common import N, H, GRAPHS, neighbours, random_start, cable_error
from day1_team2_simulator import euler_step, time_below
from day2_team1_leader import A, B, T_MOVE, leader_path, leader_control

T_ASSEMBLE = 10.0
T_HOLD = 5.0
T_TOTAL = T_ASSEMBLE + T_MOVE + T_HOLD  # 30.0 s
DT = 0.01
K = 1.0
K0 = 1.0
VMAX = 0.5


def near_corner_start(seed: int = 1, radius: float = 0.25) -> np.ndarray:
    """Each drone set down within `radius` m of its own corner at A."""
    rng = np.random.default_rng(seed)
    angles = rng.uniform(0, 2 * np.pi, size=N)
    dists = rng.uniform(0, radius, size=N)
    offsets = np.column_stack([dists * np.cos(angles), dists * np.sin(angles)])
    return A + H + offsets


def mission_leader(t: float) -> tuple[np.ndarray, np.ndarray]:
    """M1. Return leader position p0(t) and velocity p0_dot(t) for 0 <= t <= 30 s."""
    if t < T_ASSEMBLE:
        return A.copy(), np.zeros(2)
    return leader_path(t - T_ASSEMBLE)


def cap_speed(u: np.ndarray, vmax: float) -> np.ndarray:
    """M2. Limit every drone's speed to vmax, keeping its direction."""
    u_cap = np.array(u, dtype=float, copy=True)
    speeds = np.linalg.norm(u_cap, axis=1, keepdims=True)
    scale = np.minimum(1.0, vmax / np.maximum(speeds, 1e-12))
    return u_cap * scale


def mission_controller(
    p: np.ndarray,
    t: float,
    nbrs: list[list[int]],
    b: np.ndarray,
    k: float = K,
    k0: float = K0,
    vmax: float = VMAX,
) -> np.ndarray:
    """M3. Day 2 leader_control with feedforward, then speed cap."""
    p0, p0_dot = mission_leader(t)
    u = np.zeros_like(p, dtype=float)
    for i in range(len(p)):
        u[i] += p0_dot
        for j in nbrs[i]:
            u[i] += k * ((p[j] - p[i]) - (H[j] - H[i]))
        u[i] -= k0 * b[i] * (p[i] - p0 - H[i])
    return cap_speed(u, vmax)


def run_mission(p_init: np.ndarray, vmax: float = VMAX, dt: float = DT):
    """M4. Simulate the whole 30 s mission using Day 1 euler_step."""
    nbrs = neighbours(GRAPHS["ring"])
    b = np.ones(N, dtype=float)
    p = np.array(p_init, dtype=float, copy=True)
    n_steps = int(round(T_TOTAL / dt))
    ts = [0.0]
    ps = [p.copy()]
    us = []
    for m in range(n_steps):
        t = m * dt
        u = mission_controller(p, t, nbrs, b, k=K, k0=K0, vmax=vmax)
        us.append(u.copy())
        p = euler_step(p, u, dt)
        ts.append((m + 1) * dt)
        ps.append(p.copy())
    us.append(mission_controller(p, T_TOTAL, nbrs, b, k=K, k0=K0, vmax=vmax))
    return np.array(ts), np.array(ps), np.array(us)


def metrics(ts: np.ndarray, ps: np.ndarray, us: np.ndarray) -> dict:
    """M5. Compute closest approach, assembly time, max carry lag, max speed, and final errors."""
    d_min = min(
        float(np.linalg.norm(ps[:, i] - ps[:, j], axis=1).min())
        for i, j in itertools.combinations(range(N), 2)
    )
    cabs = np.array([cable_error(p) for p in ps])
    t_asm = time_below(ts, cabs, 0.01)

    carry_mask = (ts >= T_ASSEMBLE - 1e-12) & (ts <= T_ASSEMBLE + T_MOVE + 1e-12)
    lags = np.array([
        np.linalg.norm((p - H).mean(axis=0) - mission_leader(t)[0])
        for t, p in zip(ts[carry_mask], ps[carry_mask])
    ])
    max_lag = float(lags.max())
    max_speed = float(np.linalg.norm(us, axis=2).max())
    final_cab = float(cabs[-1])
    final_to_b = float(np.linalg.norm((ps[-1] - H).mean(axis=0) - B))

    all_met = (
        d_min >= 0.25
        and (t_asm is not None and t_asm <= T_ASSEMBLE)
        and max_lag <= 0.30
        and final_cab <= 0.01
        and final_to_b <= 0.05
    )
    return {
        "d_min": d_min,
        "t_asm": t_asm,
        "max_lag": max_lag,
        "max_speed": max_speed,
        "final_cab": final_cab,
        "final_to_b": final_to_b,
        "all_met": all_met,
    }


def experiment_starts():
    """M6. Compare 20 near-corner starts vs 20 random starts."""
    print("\nM6: 20 near-corner starts vs 20 random starts (VMAX = 0.5 m/s)")
    print(f"{'Start':<16}{'Collisions':>12}{'Below 0.25m':>13}{'Worst d_min':>13}{'All met':>10}")
    for label, gen in [("Near corners", near_corner_start), ("Random", random_start)]:
        dmins, mets = [], []
        for seed in range(1, 21):
            ts, ps, us = run_mission(gen(seed))
            m = metrics(ts, ps, us)
            dmins.append(m["d_min"])
            mets.append(m["all_met"])
        collisions = sum(d < 0.15 for d in dmins)
        below_25 = sum(d < 0.25 for d in dmins)
        print(f"{label:<16}{collisions:>12}{below_25:>13}{min(dmins):>13.3f}{sum(mets):>10}")


def experiment_vmax():
    """M7. Sweep VMAX = 0.2, 0.3, 0.5, 1.0 m/s from near_corner_start(1)."""
    print("\nM7: VMAX sweep from near_corner_start(1)")
    print(f"{'VMAX [m/s]':<12}{'Assembled [s]':>15}{'Max lag [m]':>13}{'All met?':>10}")
    p0 = near_corner_start(1)
    for vmax in [0.2, 0.3, 0.5, 1.0]:
        ts, ps, us = run_mission(p0, vmax=vmax)
        m = metrics(ts, ps, us)
        t_str = f"{m['t_asm']:.2f}" if m["t_asm"] is not None else "N/A"
        print(f"{vmax:<12.1f}{t_str:>15}{m['max_lag']:>13.3f}{str(m['all_met']):>10}")


def main():
    p0 = near_corner_start(1)
    ts, ps, us = run_mission(p0)
    m = metrics(ts, ps, us)
    print(f"Default Day 3 Mission (near_corner_start(1), VMAX={VMAX} m/s):")
    print(f"  d_min={m['d_min']:.3f} m, assembled={m['t_asm']:.2f} s, max_lag={m['max_lag']:.3f} m, "
          f"final_cab={m['final_cab']:.4f} m, to_B={m['final_to_b']:.4f} m, all_met={m['all_met']}")
    experiment_starts()
    experiment_vmax()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    path = np.array([mission_leader(t)[0] for t in ts])
    axes[0].plot(path[:, 0], path[:, 1], "k--", lw=1, label="leader")
    for i in range(N):
        axes[0].plot(ps[:, i, 0], ps[:, i, 1], lw=1.2, label=f"drone {i+1}")
    axes[0].set(title="Day 3 Mission: Paths", xlabel="x [m]", ylabel="y [m]", xlim=(-2, 2), ylim=(-2, 2), aspect="equal")
    axes[0].legend(frameon=False, fontsize=8)

    cabs = [cable_error(p) for p in ps]
    lags = [np.linalg.norm((p - H).mean(axis=0) - mission_leader(t)[0]) for t, p in zip(ts, ps)]
    axes[1].semilogy(ts, np.clip(cabs, 1e-6, None), label="cable error [m]")
    axes[1].semilogy(ts, np.clip(lags, 1e-6, None), label="centre lag [m]")
    axes[1].axvline(T_ASSEMBLE, color="gray", ls=":", lw=1)
    axes[1].axvline(T_ASSEMBLE + T_MOVE, color="gray", ls=":", lw=1)
    axes[1].set(title="Day 3 Mission: Errors", xlabel="time [s]", ylabel="[m]", ylim=(1e-5, 2))
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out_path = os.path.join(os.path.dirname(__file__), "day3_mission.png")
    fig.savefig(out_path, dpi=120)
    print(f"\nSaved plot to {out_path}")


if __name__ == "__main__":
    main()
