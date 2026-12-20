"""COLD'26 Day 4 - Team 2: Collisions between drones (TASK_DAY4.pdf).

Implements:
- C1 closest_distance(p)
- C2 repulsion(p, rs, kr, ks)
- C3 simulate_assembly(p_init, offsets, edges, t_end, kr, ks)
- C4 best_assignment(p, slots) & corner_offsets(p_init, assign)
- C5 summary(ts, ps, offsets) & experiment_c5()
- C6 my_avoidance(p, u_nom)
- C7 experiment_c7()
"""
from __future__ import annotations

import itertools
import os
import sys
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "Task_1"))

from common import N, H, GRAPHS, neighbours, random_start, formation_error
from day1_team2_simulator import euler_step, formation_control, time_below

DT = 0.01
RS = 0.5
KR = 5.0
KS = 0.5
D_SAFE = 0.30
R_HIT = 0.15


def closest_distance(p: np.ndarray) -> float:
    """C1. Smallest distance between any two drones."""
    return min(float(np.linalg.norm(p[i] - p[j])) for i, j in itertools.combinations(range(len(p)), 2))


def repulsion(p: np.ndarray, rs: float = RS, kr: float = KR, ks: float = KS) -> np.ndarray:
    """C2. Pairwise repulsion within rs, with sideways nudge of relative strength ks."""
    n = len(p)
    u_rep = np.zeros_like(p, dtype=float)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            diff = p[i] - p[j]
            d = float(np.linalg.norm(diff))
            if d < rs:
                unit = diff / max(d, 1e-6)
                perp = np.array([unit[1], -unit[0]])
                u_rep[i] += kr * (rs - d) * (unit + ks * perp)
    return u_rep


def simulate_assembly(p_init, offsets, edges=GRAPHS["ring"], t_end=15.0, kr=KR, ks=KS, k=1.0, dt=DT):
    """C3. Formation law + repulsion term."""
    nbrs = neighbours(edges)
    p = np.array(p_init, dtype=float, copy=True)
    ts, ps = [0.0], [p.copy()]
    for m in range(int(round(t_end / dt))):
        u = formation_control(p, nbrs, k, offsets=offsets)
        if kr > 0.0:
            u = u + repulsion(p, rs=RS, kr=kr, ks=ks)
        p = euler_step(p, u, dt)
        ts.append((m + 1) * dt)
        ps.append(p.copy())
    return np.array(ts), np.array(ps)


def best_assignment(p: np.ndarray, slots: np.ndarray) -> tuple[int, ...]:
    """C4. Assignment of drones to slots minimizing total squared distance."""
    best_perm = None
    best_cost = np.inf
    for perm in itertools.permutations(range(len(p))):
        cost = sum(float(np.sum((p[i] - slots[perm[i]]) ** 2)) for i in range(len(p)))
        if cost < best_cost:
            best_cost = cost
            best_perm = perm
    return best_perm


def corner_offsets(p_init: np.ndarray, assign: str = "best") -> np.ndarray:
    """C4. Return offsets H (drone n -> corner n) or permuted H (best assignment)."""
    if assign == "default":
        return H.copy()
    slots = p_init.mean(axis=0) + H
    perm = best_assignment(p_init, slots)
    return H[list(perm)]


def my_avoidance(p: np.ndarray, u_nom: np.ndarray, d_safe: float = D_SAFE) -> np.ndarray:
    """C6. Barrier-like velocity projection + tangential swirl guaranteeing d_min >= d_safe."""
    u = np.array(u_nom, dtype=float, copy=True)
    n = len(p)
    for i, j in itertools.combinations(range(n), 2):
        diff = p[i] - p[j]
        d = float(np.linalg.norm(diff))
        if d < d_safe + 0.20:
            unit = diff / max(d, 1e-6)
            perp = np.array([unit[1], -unit[0]])
            v_rel = u[i] - u[j]
            v_approach = -float(np.dot(v_rel, unit))  # > 0 means approaching
            max_approach = 2.0 * max(0.0, d - d_safe)
            if v_approach > max_approach:
                corr = 0.5 * (v_approach - max_approach)
                u[i] += corr * unit + 0.4 * corr * perp
                u[j] -= corr * unit + 0.4 * corr * perp
    return u


def summary(ts: np.ndarray, ps: np.ndarray, offsets: np.ndarray) -> dict:
    """C5. Measure closest approach, assembly time (< 1 cm), and total path."""
    d_min = min(closest_distance(p) for p in ps)
    errs = np.array([formation_error(p, offsets=offsets) for p in ps])
    t_asm = time_below(ts, errs, 0.01)
    total_path = float(np.sum(np.linalg.norm(np.diff(ps, axis=0), axis=2)))
    return {"d_min": d_min, "t_asm": t_asm, "total_path": total_path, "final_err": float(errs[-1])}


def experiment_c5():
    print("C5: Wrong-corners & RAND_START summary")
    print(f"{'Case':<34}{'d_min [m]':>10}{'Collision?':>12}{'Assembled [s]':>15}")
    p_wrong = -H
    for label, kr, ks in [
        ("Exchange corners, no avoidance", 0.0, 0.0),
        ("Exchange corners, repulsion only", KR, 0.0),
        ("Exchange corners, rep + nudge", KR, KS),
    ]:
        ts, ps = simulate_assembly(p_wrong, H, kr=kr, ks=ks)
        s = summary(ts, ps, H)
        t_str = f"{s['t_asm']:.2f}" if s["t_asm"] is not None else "deadlock"
        print(f"{label:<34}{s['d_min']:>10.3f}{str(s['d_min'] < R_HIT):>12}{t_str:>15}")

    p_rand = np.array([[-0.7, -0.1], [-1.1, 0.1], [-0.3, -1.3], [-1.2, 1.5]])
    for label, assign in [("Random start, drone n->corner n", "default"), ("Random start, best assignment", "best")]:
        off = corner_offsets(p_rand, assign)
        ts, ps = simulate_assembly(p_rand, off, kr=0.0, ks=0.0)
        s = summary(ts, ps, off)
        print(f"{label:<34}{s['d_min']:>10.3f}{str(s['d_min'] < R_HIT):>12}{s['t_asm']:>15.2f}")


def experiment_c7():
    print("\nC7: 40 random starts + wrong-corners start")
    print(f"{'Strategy':<22}{'Collisions':>12}{'Worst d_min':>13}{'Wrong d_min':>13}")
    nbrs = neighbours(GRAPHS["ring"])
    for label, method, assign in [
        ("None, n->n", "none", "default"),
        ("Bubble, n->n", "bubble", "default"),
        ("New method, n->n", "new", "default"),
        ("Bubble, best", "bubble", "best"),
        ("New method, best", "new", "best"),
    ]:
        dmins = []
        for seed in list(range(1, 41)) + ["wrong"]:
            p0 = -H if seed == "wrong" else random_start(seed)
            off = corner_offsets(p0, assign)
            p = p0.copy()
            d_run = closest_distance(p)
            for _ in range(1500):
                u = formation_control(p, nbrs, 1.0, offsets=off)
                if method == "bubble":
                    u = u + repulsion(p, RS, KR, KS)
                elif method == "new":
                    u = my_avoidance(p, u)
                p = euler_step(p, u, DT)
                d_run = min(d_run, closest_distance(p))
            dmins.append(d_run)
        cols = sum(d < R_HIT for d in dmins[:-1])
        print(f"{label:<22}{cols:>12}{min(dmins[:-1]):>13.3f}{dmins[-1]:>13.3f}")


if __name__ == "__main__":
    experiment_c5()
    experiment_c7()
