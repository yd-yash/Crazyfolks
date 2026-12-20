"""Automated pytest suite for Tasks 1-4 and the MuJoCo Crazyflie 2.1 Brushless simulator."""
from __future__ import annotations

import os
import sys
import numpy as np
import pytest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "Task_1"))
sys.path.insert(0, os.path.join(ROOT_DIR, "Task_2"))
sys.path.insert(0, os.path.join(ROOT_DIR, "Task_3"))
sys.path.insert(0, os.path.join(ROOT_DIR, "Task_4"))
sys.path.insert(0, ROOT_DIR)

from common import N, H, GRAPHS, neighbours, random_start, formation_error, cable_error
from day1_team1_graphs import (
    adjacency_matrix,
    laplacian,
    eigenvalues,
    is_connected,
    disconnecting_failures,
)
from day1_team2_simulator import euler_step, simulate, go_to_goal, formation_control, time_below, RING
from day2_team1_leader import A, B, T_MOVE, leader_path, leader_control, slowest_rate, carry
from day2_team2_robustness import gust, neighbours_without, simulate_events, cable_error_among
from day3_collision_avoidance import closest_approach, formation_avoidance_control, assign_slots
from day4_integrated import figure_eight_leader, full_swarm_control, metrics_among
from mujoco_sim.cf21_brushless import CrazyflieSwarmSim


# --- Task 1 tests ---
def test_task1_graphs():
    L_ring = laplacian(GRAPHS["ring"])
    assert L_ring.shape == (N, N)
    assert np.allclose(L_ring, L_ring.T)
    assert np.allclose(L_ring.sum(axis=1), 0.0)
    lam = eigenvalues(L_ring)
    assert np.allclose(lam, [0.0, 2.0, 2.0, 4.0])
    assert is_connected(GRAPHS["ring"])
    assert not is_connected([(0, 1), (2, 3)])
    assert disconnecting_failures(GRAPHS["line"]) == [2, 3]
    assert disconnecting_failures(GRAPHS["star"]) == [1]
    assert disconnecting_failures(GRAPHS["ring"]) == []


def test_task1_formation_convergence():
    p0 = random_start(1)
    nbrs = neighbours(RING)
    ts, ps = simulate(lambda p: formation_control(p, nbrs, 1.0), p0, 10.0, 0.01)
    errs = np.array([formation_error(p) for p in ps])
    assert errs[-1] < 1e-4
    t_conv = time_below(ts, errs, 1e-3)
    assert t_conv is not None and 3.5 < t_conv < 4.5


# --- Task 2 tests ---
def test_task2_leader_and_carry():
    p_start, v_start = leader_path(0.0)
    p_end, v_end = leader_path(T_MOVE)
    assert np.allclose(p_start, A)
    assert np.allclose(p_end, B)
    assert np.allclose(v_start, 0.0)
    assert np.allclose(v_end, 0.0)

    ts, ps, lag, cab = carry(GRAPHS["ring"], [1, 1, 1, 1], feedforward=True)
    assert lag.max() < 1e-3
    assert cab.max() < 1e-3
    assert slowest_rate(GRAPHS["ring"], [1, 0, 0, 0]) == pytest.approx(0.186, abs=1e-2)


def test_task2_gust_and_failure():
    p0 = H.copy()
    p1 = gust(p0, 2, (0.0, 0.3))
    assert np.allclose(p0, H)  # original unmodified
    assert np.allclose(p1[2], H[2] + np.array([0.0, 0.3]))

    ts, ps = simulate_events(random_start(1), GRAPHS["ring"], 20.0, failure=(2.0, 0))
    assert cable_error_among(ps[-1], [1, 2, 3]) < 1e-4


# --- Task 3 tests ---
def test_task3_collision_avoidance_and_assignment():
    nbrs = neighbours(GRAPHS["ring"])
    p_swap = -H
    ts, ps = simulate(
        lambda p: formation_avoidance_control(p, nbrs, k=1.0, r_s=0.5, k_r=8.0, nudge=3.0),
        p_swap,
        15.0,
        0.01,
    )
    d_min, _ = closest_approach(ps)
    assert d_min > 0.30
    assert formation_error(ps[-1]) < 1e-3

    perm, assigned_H = assign_slots(random_start(1), H)
    assert sorted(perm.tolist()) == [0, 1, 2, 3]
    assert assigned_H.shape == (4, 2)


# --- Task 4 tests ---
def test_task4_integrated_kinematic():
    edges = GRAPHS["ring"]
    b = np.array([1.0, 0.0, 1.0, 0.0])
    p = random_start(1, spread=1.5)
    _, assigned_H = assign_slots(p, H)
    nbrs = neighbours(edges)
    failed = None
    d_min_all = np.inf
    for m in range(2400):
        t = m * 0.01
        if abs(t - 6.0) < 1e-9:
            p = gust(p, 2, (0.0, 0.35))
        if failed is None and t >= 12.0 - 1e-12:
            failed = 0
            nbrs = neighbours_without(edges, 0)
            b[0] = 0.0
        active = [i for i in range(N) if i != failed]
        u = full_swarm_control(p, t, nbrs, b, leader_fn=figure_eight_leader, offsets=assigned_H, active_drones=active)
        p = euler_step(p, u, 0.01)
        _, _, d_min = metrics_among(p, active, assigned_H, figure_eight_leader(t)[0])
        d_min_all = min(d_min_all, d_min)

    cab, lead, _ = metrics_among(p, [1, 2, 3], assigned_H, figure_eight_leader(24.0)[0])
    assert d_min_all > 0.50
    assert cab < 5e-3
    assert lead < 5e-3


# --- MuJoCo tests ---
def test_mujoco_cf21_brushless_formation():
    p0 = random_start(1)
    nbrs = neighbours(GRAPHS["ring"])
    sim = CrazyflieSwarmSim(p0, z_init=1.0, sim_dt=0.002)
    for _ in range(800):  # 8.0 s
        pos3d = sim.get_positions_3d()
        v_cmd = np.clip(formation_control(pos3d[:, :2], nbrs, 1.0), -1.5, 1.5)
        sim.step_outer(v_cmd, outer_dt=0.01, z_des=1.0)
    final_pos = sim.get_positions_3d()
    assert formation_error(final_pos[:, :2]) < 0.01
    assert np.max(np.abs(final_pos[:, 2] - 1.0)) < 0.05
