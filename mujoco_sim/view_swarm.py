"""Interactive 3D MuJoCo viewer for Tasks 1-4 on Crazyflie 2.1 Brushless.

Usage:
    .venv/bin/python mujoco_sim/view_swarm.py --task 4
    .venv/bin/python mujoco_sim/view_swarm.py --task 3 --speed 1.0
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import numpy as np
import mujoco
import mujoco.viewer

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "Task_1"))
sys.path.insert(0, os.path.join(ROOT_DIR, "Task_2"))
sys.path.insert(0, os.path.join(ROOT_DIR, "Task_3"))
sys.path.insert(0, os.path.join(ROOT_DIR, "Task_4"))
sys.path.insert(0, ROOT_DIR)

from common import N, H, GRAPHS, neighbours, random_start
from day1_team2_simulator import formation_control
from day2_team1_leader import A, leader_control
from day2_team2_robustness import neighbours_without
from day3_collision_avoidance import assign_slots, formation_avoidance_control
from day4_integrated import figure_eight_leader, full_swarm_control
from mujoco_sim.cf21_brushless import CrazyflieSwarmSim


def build_scenario(task: int):
    edges = GRAPHS["ring"]
    dt = 0.01
    if task == 1:
        p_init = random_start(1)
        nbrs = neighbours(edges)
        t_end = 12.0
        def step_fn(sim, p_xy, t):
            return np.clip(formation_control(p_xy, nbrs, 1.0), -1.5, 1.5)
        return p_init, t_end, dt, step_fn

    if task == 2:
        p_init = A + H
        b = np.array([1.0, 0.0, 0.0, 0.0])
        state = {"nbrs": neighbours(edges), "failed": None}
        t_end = 30.0
        def step_fn(sim, p_xy, t):
            if 5.0 <= t < 5.25:
                sim.set_wind_gust(2, np.array([0.0, 0.14, 0.0]))
            else:
                sim.clear_wind_gusts()
            if state["failed"] is None and t >= 9.0 - 1e-12:
                state["failed"] = 0
                sim.fail_drone(0)
                state["nbrs"] = neighbours_without(edges, 0)
                b[0] = 0.0
            u = np.clip(leader_control(p_xy, t, state["nbrs"], b, feedforward=True), -1.5, 1.5)
            if state["failed"] is not None:
                u[state["failed"]] = 0.0
            return u
        return p_init, t_end, dt, step_fn

    if task == 3:
        p_init = -H
        nbrs = neighbours(edges)
        t_end = 15.0
        def step_fn(sim, p_xy, t):
            return formation_avoidance_control(
                p_xy, nbrs, k=1.0, offsets=H, r_s=0.70, k_r=12.0, nudge=6.0, v_max=1.0
            )
        return p_init, t_end, dt, step_fn

    # Task 4 (default)
    p_init = random_start(1, spread=1.5)
    _, assigned_H = assign_slots(p_init, H)
    b = np.array([1.0, 0.0, 1.0, 0.0])
    state = {"nbrs": neighbours(edges), "failed": None}
    t_end = 24.0
    def step_fn(sim, p_xy, t):
        if 6.0 <= t < 6.25:
            sim.set_wind_gust(2, np.array([0.0, 0.16, 0.0]))
        else:
            sim.clear_wind_gusts()
        if state["failed"] is None and t >= 12.0 - 1e-12:
            state["failed"] = 0
            sim.fail_drone(0)
            state["nbrs"] = neighbours_without(edges, 0)
            b[0] = 0.0
        active = [i for i in range(N) if i != state["failed"]]
        return full_swarm_control(
            p_xy, t, state["nbrs"], b,
            leader_fn=figure_eight_leader, offsets=assigned_H,
            k=1.5, k0=1.5, feedforward=True,
            r_s=0.70, k_r=12.0, nudge=6.0, v_max=1.2,
            active_drones=active,
        )
    return p_init, t_end, dt, step_fn


def main():
    parser = argparse.ArgumentParser(description="Interactive MuJoCo viewer for Crazyflie 2.1 Brushless swarm.")
    parser.add_argument("--task", type=int, choices=[1, 2, 3, 4], default=4, help="Task scenario to visualize (1-4)")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier (1.0 = real-time)")
    parser.add_argument("--headless-check", action="store_true", help="Run 10 steps without opening GUI (for testing)")
    args = parser.parse_args()

    p_init, t_end, dt, step_fn = build_scenario(args.task)
    sim = CrazyflieSwarmSim(p_init, z_init=1.0, sim_dt=0.002)
    n_steps = int(round(t_end / dt))

    if args.headless_check:
        for m in range(min(10, n_steps)):
            p_xy = sim.get_positions_3d()[:, :2]
            sim.step_outer(step_fn(sim, p_xy, m * dt), outer_dt=dt, z_des=1.0)
        print(f"Headless check passed for Task {args.task}.")
        return

    with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
        viewer.cam.distance = 4.5
        viewer.cam.elevation = -35.0
        viewer.cam.azimuth = 45.0
        for m in range(n_steps):
            if not viewer.is_running():
                break
            t_wall = time.perf_counter()
            p_xy = sim.get_positions_3d()[:, :2]
            v_cmd = step_fn(sim, p_xy, m * dt)
            sim.step_outer(v_cmd, outer_dt=dt, z_des=1.0)
            viewer.sync()
            elapsed = time.perf_counter() - t_wall
            sleep_dt = (dt / max(args.speed, 1e-3)) - elapsed
            if sleep_dt > 0:
                time.sleep(sleep_dt)


if __name__ == "__main__":
    main()
