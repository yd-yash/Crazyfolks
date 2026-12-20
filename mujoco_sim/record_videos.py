"""Render MP4 videos of the Crazyflie 2.1 Brushless MuJoCo swarm for PowerPoint.

Produces:
1. mujoco_sim/crazyflie_straight_line.mp4  (Day 3 mission: A -> B straight-line carry)
2. mujoco_sim/crazyflie_figure8.mp4        (Day 4 figure-8 trajectory tracking)
"""
from __future__ import annotations

import os
import sys
import numpy as np
import mujoco
import imageio.v2 as imageio

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "Task_1"))
sys.path.insert(0, os.path.join(ROOT_DIR, "Task_2"))
sys.path.insert(0, os.path.join(ROOT_DIR, "Task_3"))
sys.path.insert(0, os.path.join(ROOT_DIR, "Task_4"))
sys.path.insert(0, ROOT_DIR)

from common import N, H, GRAPHS, neighbours, random_start
from day3_mission import DT, T_TOTAL, VMAX, near_corner_start, mission_controller
from day3_collision_avoidance import assign_slots
from day4_integrated import figure_eight_leader, full_swarm_control
from mujoco_sim.cf21_brushless import CrazyflieSwarmSim


def render_video(out_path: str, p_init: np.ndarray, t_traj: float, step_fn, fps: int = 30, z_hover: float = 0.8):
    t_takeoff = 2.0
    t_hover = 1.0
    t_land = 2.0
    t_pre = t_takeoff + t_hover
    t_total = t_pre + t_traj + t_land
    z_ground = 0.02

    sim = CrazyflieSwarmSim(p_init, z_init=z_ground, sim_dt=0.002)
    renderer = mujoco.Renderer(sim.model, height=720, width=720)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.0, 0.0, 0.4]
    cam.distance = 5.5
    cam.elevation = -75.0
    cam.azimuth = 0.0

    n_steps = int(round(t_total / DT))
    render_every = max(1, int(round((1.0 / fps) / DT)))

    writer = imageio.get_writer(out_path, fps=fps, codec="libx264", quality=8)
    try:
        for m in range(n_steps):
            t = m * DT
            p_xy = sim.get_positions_3d()[:, :2]
            if t < t_takeoff:
                z_des = z_ground + (z_hover - z_ground) * (t / t_takeoff)
                v_cmd = np.zeros_like(p_xy)
            elif t < t_pre:
                z_des = z_hover
                v_cmd = np.zeros_like(p_xy)
            elif t < t_pre + t_traj:
                z_des = z_hover
                v_cmd = step_fn(p_xy, t - t_pre)
            else:
                tau_land = min(1.0, (t - (t_pre + t_traj)) / t_land)
                z_des = z_hover + (z_ground - z_hover) * tau_land
                v_cmd = np.zeros_like(p_xy)

            sim.step_outer(v_cmd, outer_dt=DT, z_des=z_des)
            if m % render_every == 0:
                renderer.update_scene(sim.data, camera=cam)
                writer.append_data(renderer.render())
    finally:
        writer.close()
        renderer.close()
    print(f"Saved video: {out_path}")


def main():
    nbrs = neighbours(GRAPHS["ring"])
    b_all = np.ones(N, dtype=float)

    # 1. Straight-line trajectory (Day 3 Mission: A=(-1,-1) to B=(1,1))
    p_straight = near_corner_start(1)
    render_video(
        os.path.join(os.path.dirname(__file__), "crazyflie_straight_line.mp4"),
        p_straight,
        T_TOTAL,
        lambda p_xy, t: mission_controller(p_xy, t, nbrs, b_all, vmax=VMAX),
        fps=30,
        z_hover=0.8,
    )

    # 2. Figure-8 trajectory (Day 4 integrated controller, all 4 drones)
    p_fig8 = random_start(1, spread=1.5)
    _, assigned_H = assign_slots(p_fig8, H)
    b_fig8 = np.array([1.0, 0.0, 1.0, 0.0])
    render_video(
        os.path.join(os.path.dirname(__file__), "crazyflie_figure8.mp4"),
        p_fig8,
        24.0,
        lambda p_xy, t: full_swarm_control(
            p_xy, t, nbrs, b_fig8,
            leader_fn=figure_eight_leader, offsets=assigned_H,
            k=1.5, k0=1.5, feedforward=True,
            r_s=0.70, k_r=12.0, nudge=6.0, v_max=1.2,
        ),
        fps=30,
        z_hover=0.8,
    )


if __name__ == "__main__":
    main()
