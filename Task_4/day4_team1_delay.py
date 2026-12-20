"""COLD'26 Day 4 - Team 1: Delay (TASK_DAY4.pdf).

Implements:
- C1 simulate_delayed(p_init, edges, t_end, tau, k, gusts)
- C2 max_stable_gain(edges, tau) & experiment_c2()
- C3 experiment_c3()
- C4 max_delay(edges, k) & experiment_c4()
- C5 discrete_poles(k, lam, tau, dt), discrete_limit(lam, tau, dt), experiment_c5()
"""
from __future__ import annotations

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "Task_1"))
sys.path.insert(0, os.path.join(ROOT_DIR, "Task_2"))

from common import H, GRAPHS, neighbours, random_start, cable_error, formation_error
from day1_team1_graphs import laplacian, eigenvalues
from day1_team2_simulator import euler_step, formation_control, time_below
from day2_team2_robustness import gust

DT = 0.01
TAU = 0.1


def simulate_delayed(p_init, edges, t_end, tau=TAU, k=1.0, gusts=(), dt=DT):
    """C1. Formation law with positions delayed by tau seconds (d = round(tau/dt) steps)."""
    nbrs = neighbours(edges)
    d_steps = int(round(tau / dt))
    n_steps = int(round(t_end / dt))
    pending = sorted(gusts, key=lambda g: g[0])

    p0 = np.array(p_init, dtype=float, copy=True)
    history = [p0.copy()]
    ts = [0.0]

    for m in range(n_steps):
        t = m * dt
        p_cur = history[-1].copy()
        while pending and pending[0][0] <= t + 1e-12:
            _, drone, push = pending.pop(0)
            p_cur = gust(p_cur, drone, push)
        history[-1] = p_cur

        idx_delayed = max(0, len(history) - 1 - d_steps)
        p_del = history[idx_delayed]
        u = formation_control(p_del, nbrs, k)
        p_next = euler_step(p_cur, u, dt)
        history.append(p_next)
        ts.append((m + 1) * dt)

    return np.array(ts), np.array(history)


def converges(edges, k, tau, t_end=25.0):
    """Return True if formation error decays below 1e-3 m from random_start(1)."""
    ts, ps = simulate_delayed(random_start(1), edges, t_end, tau=tau, k=k)
    errs = np.array([formation_error(p) if np.all(np.isfinite(p)) else np.inf for p in ps])
    return bool(np.isfinite(errs[-1]) and errs[-1] < 1e-3)


def max_stable_gain(edges, tau=TAU):
    """C2. Largest gain (within 0.05) for which the delayed formation converges."""
    lo, hi = 0.05, 15.0
    while converges(edges, hi, tau):
        hi *= 1.5
        if hi > 100.0:
            break
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if converges(edges, mid, tau):
            lo = mid
        else:
            hi = mid
    return round(lo, 2)


def max_delay(edges, k=1.0):
    """C4. Largest delay (within 0.005 s) for which the formation still converges."""
    lo, hi = 0.0, 2.0
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        if converges(edges, k, mid):
            lo = mid
        else:
            hi = mid
    return round(lo, 3)


def discrete_poles(k, lam, tau, dt=DT):
    """C5. Poles of G(z) = E(z)/W(z): roots of z^(d+1) - z^d + k*lam*dt = 0."""
    d = int(round(tau / dt))
    coeffs = np.zeros(d + 2)
    coeffs[0] = 1.0
    coeffs[1] = -1.0
    coeffs[-1] = k * lam * dt
    return np.roots(coeffs)


def discrete_limit(lam, tau, dt=DT):
    """C5. Largest gain (within 0.001) with every pole inside |z| < 1."""
    lo, hi = 0.0, 20.0
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        poles = discrete_poles(mid, lam, tau, dt)
        if np.max(np.abs(poles)) < 1.0 - 1e-9:
            lo = mid
        else:
            hi = mid
    return round(lo, 3)


def experiment_c2():
    print("C2: Max stable gain with delay tau = 0.1 s")
    print(f"{'Graph':<12}{'lam_n':>8}{'Pred k_max':>12}{'Meas k_max':>12}")
    for name, edges in GRAPHS.items():
        lam_n = float(eigenvalues(laplacian(edges))[-1])
        pred = np.pi / (2.0 * lam_n * TAU)
        meas = max_stable_gain(edges, TAU)
        print(f"{name:<12}{lam_n:>8.3f}{pred:>12.3f}{meas:>12.2f}")


def experiment_c3():
    print("\nC3: Gust recovery on ring (tau=0.1 s, push=(0, 0.3) m on drone 3)")
    gains = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
    for k in gains:
        ts, ps = simulate_delayed(H, GRAPHS["ring"], 25.0, tau=TAU, k=k, gusts=[(1.0, 2, (0.0, 0.3))])
        cabs = np.array([cable_error(p) for p in ps])
        mask = ts >= 1.0 - 1e-12
        t_rec = time_below(ts[mask] - 1.0, cabs[mask], 1e-3)
        print(f"  k={k:<4.1f} -> recovery time = {f'{t_rec:.2f} s' if t_rec is not None else 'N/A'}")


def experiment_c4():
    lam_n = float(eigenvalues(laplacian(GRAPHS["ring"]))[-1])
    pred_tau = np.pi / (2.0 * 1.0 * lam_n)
    meas_tau = max_delay(GRAPHS["ring"], k=1.0)
    print(f"\nC4: Max delay on ring (k=1): predicted={pred_tau:.3f} s, measured={meas_tau:.3f} s")


def experiment_c5():
    print("\nC5: Continuous vs Discrete z-domain k_max (tau=0.1 s, dt=0.01 s)")
    print(f"{'Graph':<12}{'Cont k_max':>12}{'Disc k_max':>12}{'Meas (C2)':>12}")
    for name, edges in GRAPHS.items():
        lam_n = float(eigenvalues(laplacian(edges))[-1])
        cont = np.pi / (2.0 * lam_n * TAU)
        disc = discrete_limit(lam_n, TAU, DT)
        meas = max_stable_gain(edges, TAU)
        print(f"{name:<12}{cont:>12.3f}{disc:>12.3f}{meas:>12.2f}")


if __name__ == "__main__":
    experiment_c2()
    experiment_c3()
    experiment_c4()
    experiment_c5()
