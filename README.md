# Crazyfolks — Crazyflie Swarm Consensus Control (COLD'26)

Consensus-based formation control, leader-follower tracking, collision avoidance, and 3D MuJoCo physics simulation for a Crazyflie 2.1 Brushless swarm, developed at the **COLD'26 Winter School**.

## Repository Structure

```text
.
├── Task_1/          # Graph connectivity & consensus formation
├── Task_2/          # Leader-follower tracking, wind gusts & drone failure robustness
├── Task_3/          # Collision avoidance, slot assignment & trajectory mission
├── Task_4/          # Communication delays, assembly & integrated swarm control
├── mujoco_sim/      # 3D Crazyflie 2.1 Brushless MuJoCo simulation & interactive viewer
├── hardware/        # Real Crazyflie hardware scripts, YAML configs & flight logs
├── report/          # LaTeX source & compiled PDF reports
├── presentation/    # Presentation slides, presenter script & demo videos
├── docs/            # Task specifications (TASK_DAY1-4.pdf) & prerequisites
├── tests/           # Pytest suite covering Tasks 1-4 and MuJoCo
└── check_env.py     # Python environment & dependency checker
```

## Setup

Create and activate a Python virtual environment (Python >= 3.9), then install the dependencies:

```bash
python3 -m venv ~/envs/cold26
source ~/envs/cold26/bin/activate
pip install numpy scipy matplotlib pytest networkx setuptools mujoco
```

Verify the environment and run the test suite:

```bash
python check_env.py
pytest tests/test_swarm.py -v
```

## Running the Tasks

```bash
# Task 1: Graph connectivity & consensus formation
python Task_1/day1_joint.py

# Task 2: Leader-follower, gusts & robustness
python Task_2/day2_joint.py

# Task 3: Collision avoidance & mission
python Task_3/day3_collision_avoidance.py
python Task_3/day3_mission.py

# Task 4: Integrated delay & assembly
python Task_4/day4_integrated.py
```

## MuJoCo 3D Simulation

Launch the interactive 3D MuJoCo viewer for any task (`1`, `2`, `3`, or `4`):

```bash
python mujoco_sim/view_swarm.py --task 1
python mujoco_sim/view_swarm.py --task 2
python mujoco_sim/view_swarm.py --task 3
python mujoco_sim/view_swarm.py --task 4
```

Run headless MuJoCo evaluation and 3-way comparison (Kinematic vs. MuJoCo vs. Hardware):

```bash
python mujoco_sim/run_day1_mujoco.py
python mujoco_sim/run_day2_mujoco.py
python mujoco_sim/run_day3_mujoco.py
python mujoco_sim/run_day3_mission_mujoco.py
python mujoco_sim/run_day4_mujoco.py
```
