"""MuJoCo model and inner-loop controller for a 4-drone Crazyflie 2.1 Brushless swarm.

Physical parameters are tailored to the Crazyflie 2.1 Brushless:
- Mass: 35 g (0.035 kg)
- Arm length (center to motor): 0.046 m (X-configuration, d = 0.046 / sqrt(2))
- Max thrust per motor: 0.25 N (total 1.0 N, ~2.9x thrust-to-weight)
"""
from __future__ import annotations

import math
import numpy as np
import mujoco

MASS = 0.035
GRAVITY = 9.81
ARM_LEN = 0.046
D_XY = ARM_LEN / math.sqrt(2.0)
IXX = 1.66e-5
IYY = 1.66e-5
IZZ = 2.93e-5
K_YAW = 0.006
MAX_MOTOR_THRUST = 0.25

DRONE_COLORS = [
    "0.12 0.47 0.71 1",
    "1.00 0.50 0.05 1",
    "0.17 0.63 0.17 1",
    "0.84 0.15 0.16 1",
]


def build_swarm_xml(n_drones: int = 4, dt: float = 0.002) -> str:
    """Generate an MJCF XML string for `n_drones` Crazyflie 2.1 Brushless quadrotors."""
    bodies = []
    actuators = []

    motor_offsets = [
        ( D_XY, -D_XY, -1.0),  # m0: front-right, CW
        (-D_XY, -D_XY,  1.0),  # m1: rear-right,  CCW
        (-D_XY,  D_XY, -1.0),  # m2: rear-left,   CW
        ( D_XY,  D_XY,  1.0),  # m3: front-left,  CCW
    ]

    for i in range(n_drones):
        color = DRONE_COLORS[i % len(DRONE_COLORS)]
        motor_sites = "\n".join(
            f'      <site name="cf{i}_m{k}" pos="{mx:.5f} {my:.5f} 0.005" size="0.004" rgba="0.2 0.2 0.2 1"/>'
            f'\n      <geom name="cf{i}_prop{k}" type="cylinder" pos="{mx:.5f} {my:.5f} 0.008" size="0.023 0.0015" rgba="0.8 0.8 0.8 0.6" contype="0" conaffinity="0"/>'
            for k, (mx, my, _) in enumerate(motor_offsets)
        )
        bodies.append(
            f"""    <body name="cf{i}" pos="0 0 1.0">
      <freejoint name="cf{i}_joint"/>
      <inertial pos="0 0 0" mass="{MASS}" diaginertia="{IXX} {IYY} {IZZ}"/>
      <geom name="cf{i}_body" type="box" size="0.015 0.015 0.008" rgba="{color}"/>
      <geom name="cf{i}_arm_a" type="capsule" fromto="{-D_XY:.5f} {-D_XY:.5f} 0 {D_XY:.5f} {D_XY:.5f} 0" size="0.0025" rgba="0.2 0.2 0.2 1"/>
      <geom name="cf{i}_arm_b" type="capsule" fromto="{-D_XY:.5f} {D_XY:.5f} 0 {D_XY:.5f} {-D_XY:.5f} 0" size="0.0025" rgba="0.2 0.2 0.2 1"/>
{motor_sites}
    </body>"""
        )
        for k, (_, _, yaw_sign) in enumerate(motor_offsets):
            gear_z = yaw_sign * K_YAW
            actuators.append(
                f'    <motor name="cf{i}_act{k}" site="cf{i}_m{k}" gear="0 0 1 0 0 {gear_z:.5f}" '
                f'ctrllimited="true" ctrlrange="0 {MAX_MOTOR_THRUST}"/>'
            )

    return f"""<mujoco model="cf21_brushless_swarm">
  <option timestep="{dt}" gravity="0 0 -{GRAVITY}" integrator="RK4"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.82 0.84 0.87" rgb2="0.72 0.74 0.78" width="512" height="512"/>
    <material name="grid_mat" texture="grid" texrepeat="6 6" reflectance="0" specular="0"/>
  </asset>
  <worldbody>
    <light pos="2 2 5" dir="-0.3 -0.3 -1" diffuse="0.85 0.85 0.85" specular="0 0 0"/>
    <geom name="floor" type="plane" size="5 5 0.1" material="grid_mat"/>
{chr(10).join(bodies)}
  </worldbody>
  <actuator>
{chr(10).join(actuators)}
  </actuator>
</mujoco>"""


def quat_to_euler(q: np.ndarray) -> tuple[float, float, float]:
    """Convert MuJoCo quaternion [w, x, y, z] to (roll, pitch, yaw) in radians."""
    w, x, y, z = q
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


class CrazyflieController:
    """Cascaded velocity + altitude + attitude PID controller for Crazyflie 2.1 Brushless."""

    def __init__(
        self,
        kp_vel_xy: float = 2.2,
        kp_z: float = 12.0,
        kd_z: float = 6.0,
        kp_att: float = 180.0,
        kd_att: float = 24.0,
        kp_yaw: float = 40.0,
        kd_yaw: float = 10.0,
        max_tilt: float = 0.35,
    ):
        self.kp_vel_xy = kp_vel_xy
        self.kp_z = kp_z
        self.kd_z = kd_z
        self.kp_att = kp_att
        self.kd_att = kd_att
        self.kp_yaw = kp_yaw
        self.kd_yaw = kd_yaw
        self.max_tilt = max_tilt

    def compute_motors(
        self,
        pos: np.ndarray,
        quat: np.ndarray,
        vel: np.ndarray,
        ang_vel: np.ndarray,
        v_des_xy: np.ndarray,
        z_des: float = 1.0,
        yaw_des: float = 0.0,
    ) -> np.ndarray:
        """Compute 4 motor thrusts [N] from current 3D state and desired (vx, vy, z)."""
        roll, pitch, yaw = quat_to_euler(quat)

        ax_des = self.kp_vel_xy * (v_des_xy[0] - vel[0])
        ay_des = self.kp_vel_xy * (v_des_xy[1] - vel[1])
        az_des = GRAVITY + self.kp_z * (z_des - pos[2]) - self.kd_z * vel[2]

        # Rotate desired horizontal acceleration into yaw-aligned body frame
        cy, sy = math.cos(yaw), math.sin(yaw)
        ax_body = cy * ax_des + sy * ay_des
        ay_body = -sy * ax_des + cy * ay_des

        roll_des = float(np.clip(-ay_body / GRAVITY, -self.max_tilt, self.max_tilt))
        pitch_des = float(np.clip(ax_body / GRAVITY, -self.max_tilt, self.max_tilt))

        cos_tilt = max(0.5, math.cos(roll) * math.cos(pitch))
        total_thrust = MASS * max(0.0, az_des) / cos_tilt

        yaw_err = math.atan2(math.sin(yaw_des - yaw), math.cos(yaw_des - yaw))
        tau_x = IXX * (self.kp_att * (roll_des - roll) - self.kd_att * ang_vel[0])
        tau_y = IYY * (self.kp_att * (pitch_des - pitch) - self.kd_att * ang_vel[1])
        tau_z = IZZ * (self.kp_yaw * yaw_err - self.kd_yaw * ang_vel[2])

        f0 = 0.25 * (total_thrust - tau_x / D_XY - tau_y / D_XY - tau_z / K_YAW)
        f1 = 0.25 * (total_thrust - tau_x / D_XY + tau_y / D_XY + tau_z / K_YAW)
        f2 = 0.25 * (total_thrust + tau_x / D_XY + tau_y / D_XY - tau_z / K_YAW)
        f3 = 0.25 * (total_thrust + tau_x / D_XY - tau_y / D_XY + tau_z / K_YAW)
        return np.clip([f0, f1, f2, f3], 0.0, MAX_MOTOR_THRUST)


class CrazyflieSwarmSim:
    """Wrapper managing a 4-drone MuJoCo simulation driven by a 2D outer-loop controller."""

    def __init__(self, p_init_xy: np.ndarray, z_init: float = 1.0, sim_dt: float = 0.002):
        self.n_drones = len(p_init_xy)
        self.sim_dt = sim_dt
        self.model = mujoco.MjModel.from_xml_string(build_swarm_xml(self.n_drones, dt=sim_dt))
        self.data = mujoco.MjData(self.model)
        self.controller = CrazyflieController()
        self.failed_drones: set[int] = set()
        self.body_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"cf{i}") for i in range(self.n_drones)]
        self.reset(p_init_xy, z_init=z_init)

    def reset(self, p_init_xy: np.ndarray, z_init: float = 1.0) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.failed_drones.clear()
        for i in range(self.n_drones):
            qpos_adr = self.model.jnt_qposadr[i]
            self.data.qpos[qpos_adr : qpos_adr + 3] = [p_init_xy[i, 0], p_init_xy[i, 1], z_init]
            self.data.qpos[qpos_adr + 3 : qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(self.model, self.data)

    def fail_drone(self, drone_idx: int) -> None:
        """Cut all four motors on `drone_idx`."""
        self.failed_drones.add(drone_idx)

    def set_wind_gust(self, drone_idx: int, force_3d: np.ndarray) -> None:
        """Apply an external 3D wind force [N] to `drone_idx`."""
        self.data.xfrc_applied[self.body_ids[drone_idx], :3] = force_3d

    def clear_wind_gusts(self) -> None:
        """Remove all external wind forces."""
        self.data.xfrc_applied[:, :] = 0.0

    def get_positions_3d(self) -> np.ndarray:
        pos = np.zeros((self.n_drones, 3))
        for i in range(self.n_drones):
            qpos_adr = self.model.jnt_qposadr[i]
            pos[i] = self.data.qpos[qpos_adr : qpos_adr + 3]
        return pos

    def step_outer(self, v_cmds_xy: np.ndarray, outer_dt: float = 0.01, z_des: float = 1.0) -> None:
        """Advance the MuJoCo physics by `outer_dt` holding `v_cmds_xy` (shape (N, 2))."""
        substeps = max(1, int(round(outer_dt / self.sim_dt)))
        for _ in range(substeps):
            for i in range(self.n_drones):
                if i in self.failed_drones:
                    self.data.ctrl[4 * i : 4 * (i + 1)] = 0.0
                    continue
                qpos_adr = self.model.jnt_qposadr[i]
                qvel_adr = self.model.jnt_dofadr[i]
                pos = self.data.qpos[qpos_adr : qpos_adr + 3]
                quat = self.data.qpos[qpos_adr + 3 : qpos_adr + 7]
                vel = self.data.qvel[qvel_adr : qvel_adr + 3]
                ang_vel = self.data.qvel[qvel_adr + 3 : qvel_adr + 6]
                motors = self.controller.compute_motors(
                    pos, quat, vel, ang_vel, v_cmds_xy[i], z_des=z_des
                )
                self.data.ctrl[4 * i : 4 * (i + 1)] = motors
            mujoco.mj_step(self.model, self.data)
