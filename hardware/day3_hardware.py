# -*- coding: utf-8 -*-
"""COLD'26 Day 3 - Part B (both teams): flying the Part A simulation on the Crazyflies.

Built on the lab's tested formation script (high-level commander, one thread per drone, go_to set-points):
its functions are kept with the same names. What changes is where the set-points come from: instead of a
hard-coded V-formation around a keyboard-driven leader, every drone follows the path that YOUR functions
plan for it from the drones' real start positions:

    hover      the drones hold where they took off (works with 1-4 drones in URIS: test them one at a time)
    formation  your Day 1 simulate + formation_control (+ Part A cap_speed): the square forms where they took off
    mission    your Part A run_mission: assemble at A, carry to B, hold
    circle     your Part A run_mission with the leader going round a circle (settings CIRCLE_* in
               day3_config.py; the same as day3_mission.py --path circle): assemble at the circle's start
               point, go round, hold. The square keeps its orientation; each drone traces its own circle.

    python day3_hardware.py --mode mission            desk check: plan from a near-corner start, check, plot
    python day3_hardware.py --mode mission --real     REAL DRONES (only with the TA, kill switch ready)

Every real flight is recorded: the estimated positions of all drones every 50 ms, next to the planned ones,
are saved as day3_flight_<mode>_<time>.csv with a plot (.png) and a summary (.txt) of what to note.

There is no collision avoidance yet (Day 4). Real flights start only from positions near each drone's own
corner: the script checks this, and checks the whole plan, before anything takes off.
Drones are labelled 1-4; drone n is index n-1 and uses URIS[n-1] in day3_config.py.
"""
import argparse
import itertools
import time
import threading
import numpy as np

import day3_config as cfg
import day2_team1_leader as day2
from common import N, H, GRAPHS, neighbours, cable_error
from day1_team2_simulator import simulate, formation_control, euler_step, time_below
from day3_mission import (cap_speed, run_mission, metrics, requirements_met, print_metrics,
                          mission_leader, near_corners_start, circle_start, circle_leader, circle_path)

SETPOINT_PERIOD = 0.05     # a go_to set-point every 50 ms, as in the tested script
GO_TO_DURATION = 0.3       # each go_to reaches its set-point in 0.3 s, as in the tested script
READY_TIMEOUT = 10.0       # all drones must be airborne within this time after their own take-off [s]


# ---------------------------------------------------------------------------
# Tested functions from the lab's formation script (unchanged).

def activate_mellinger_controller(scf, use_mellinger):
    controller = 1
    if use_mellinger:
        controller = 2
    scf.cf.param.set_value('stabilizer.controller', controller)


def arm(scf):
    scf.cf.platform.send_arming_request(True)
    time.sleep(1.0)


def disarm(scf):
    scf.cf.platform.send_arming_request(False)
    time.sleep(1.0)


def land(scf, duration=2.0):
    scf.cf.high_level_commander.land(0.0, duration)
    time.sleep(duration + 0.5)


# ---------------------------------------------------------------------------
# The plan: your Day 1, Day 2 and Part A functions, run from the real start positions.

def plan_flight(mode, start_xy):
    """Return times (T,) and planned horizontal positions (T, 4, 2) for the chosen mode, starting at start_xy.
    Stops with a message (nothing flies) if a function it needs is not written yet."""
    try:
        return _plan(mode, np.asarray(start_xy, dtype=float))
    except NotImplementedError as missing:
        raise SystemExit(f"{missing}: finish Part A first (nothing has flown)")


def leader_for(mode):
    """The virtual leader of a mode (None for hover and formation)."""
    return {"mission": mission_leader, "circle": circle_leader}.get(mode)


def plan_circle(start_xy):
    """The same as the mission, with the leader going round the circle: your Part A run_mission inside
    circle_path() (your Day 2 leader_control, Day 1 euler_step, Part A cap_speed)."""
    with circle_path():
        ts, ps, us = run_mission(start_xy)
    return ts, ps


def _plan(mode, start_xy):
    if mode == "hover":
        ts = np.arange(0.0, 10.0 + 1e-9, cfg.DT)
        return ts, np.repeat(start_xy[None], len(ts), axis=0)
    if mode == "formation":
        nbrs = neighbours(GRAPHS[cfg.GRAPH])
        return simulate(lambda p: cap_speed(formation_control(p, nbrs, cfg.K, H)), start_xy, 15.0, cfg.DT)
    if mode == "mission":
        ts, ps, us = run_mission(start_xy)
        return ts, ps
    if mode == "circle":
        return plan_circle(start_xy)
    raise ValueError(mode)


def check_start(mode, start_xy):
    """Without collision avoidance, every drone must start near its own corner (around A for the mission,
    around the take-off centre for the formation) and every two drones well apart. Returns the problems."""
    problems = []
    if mode != "hover":
        centre = {"mission": np.array(cfg.A), "circle": circle_start()}.get(mode, start_xy.mean(axis=0))
        for i in range(N):
            d = np.linalg.norm(start_xy[i] - centre - H[i])
            if d > cfg.START_TOLERANCE:
                problems.append(f"drone {i + 1} is {d:.2f} m from its corner {np.round(centre + H[i], 2)}")
    for i, j in itertools.combinations(range(len(start_xy)), 2):
        d = np.linalg.norm(start_xy[i] - start_xy[j])
        if d < cfg.MIN_START_SEP:
            problems.append(f"drones {i + 1} and {j + 1} are only {d:.2f} m apart")
    return problems


def check_plan(mode, ts, ps):
    """The planned flight must stay inside the geofence, keep the drones apart and (mission) meet the requirements."""
    problems = []
    if np.abs(ps).max() > cfg.GEOFENCE:
        problems.append(f"the plan leaves the geofence (|x| or |y| up to {np.abs(ps).max():.2f} m)")
    pairs = list(itertools.combinations(range(ps.shape[1]), 2))
    d_min = min(min(np.linalg.norm(p[i] - p[j]) for i, j in pairs) for p in ps) if pairs else np.inf
    if d_min < cfg.REQ_D_MIN:
        problems.append(f"two drones come {d_min:.2f} m apart in the plan")
    if mode == "mission":
        us = np.vstack([np.diff(ps, axis=0) / cfg.DT, np.zeros((1, N, 2))])
        m = metrics(ts, ps, us)
        print("Planned mission:")
        print_metrics(m)
        if not requirements_met(m, show=True):
            problems.append("the planned mission does not meet every requirement")
    if mode == "circle":
        shape = np.array([cable_error(p) for p in ps])
        t_asm = time_below(ts, shape, 0.01)
        on_circle = (ts >= cfg.T_ASSEMBLE) & (ts <= cfg.T_ASSEMBLE + cfg.T_CIRCLE)
        lag = np.array([np.linalg.norm(p.mean(axis=0) - circle_leader(t)[0]) for t, p in zip(ts, ps)])
        speed = np.linalg.norm(np.diff(ps, axis=0), axis=2).max() / cfg.DT
        print(f"Planned circle: radius {cfg.CIRCLE_RADIUS} m, {cfg.LAPS} lap(s) in {cfg.T_CIRCLE:.0f} s; "
              f"assembled at {t_asm if t_asm is None else round(t_asm, 2)} s, max lag {lag[on_circle].max():.3f} m, "
              f"max speed {speed:.3f} m/s, final shape {shape[-1]:.4f} m")
        if t_asm is None or t_asm >= cfg.T_ASSEMBLE:
            problems.append("the square does not assemble before the circle starts")
        if lag[on_circle].max() > cfg.REQ_MAX_LAG:
            problems.append(f"the square lags the leader by {lag[on_circle].max():.2f} m on the circle")
    return problems


def setpoint(plan, idx, t):
    """Planned position (x, y, HEIGHT) of drone idx at flight time t; before 0 the start, after the end the last."""
    ts, ps = plan
    k = int(np.clip(round(t / (ts[1] - ts[0])), 0, len(ts) - 1))
    return np.array([ps[k, idx, 0], ps[k, idx, 1], cfg.HEIGHT])


# ---------------------------------------------------------------------------
# Recording the real flight (logging as in the tested script's leaderhunter_control).

def start_position_logging(scf, idx, shared_state, log_period=0.05):
    """Log this drone's estimated position every 50 ms into shared_state['real'][idx]. Returns the LogConfig."""
    from cflib.crazyflie.log import LogConfig
    logconf = LogConfig(name='Position', period_in_ms=int(log_period * 1000))
    logconf.add_variable('stateEstimate.x', 'float')
    logconf.add_variable('stateEstimate.y', 'float')
    logconf.add_variable('stateEstimate.z', 'float')

    def log_callback(timestamp, data, logconf):
        shared_state['real'][idx] = (data['stateEstimate.x'], data['stateEstimate.y'], data['stateEstimate.z'])

    scf.cf.log.add_config(logconf)
    logconf.data_received_cb.add_callback(log_callback)
    logconf.start()
    return logconf


def summarise_flight(mode, record, name):
    """Save the recorded flight (CSV and plots) and print what the students must note. record: list of
    (t, leader_xy, planned (4, 2), real (4, 3)) taken every 50 ms by mission_leader_control."""
    import matplotlib.pyplot as plt
    from common import cable_error
    if not record:
        print("nothing was recorded")
        return
    ts = np.array([r[0] for r in record])
    leader = np.array([r[1] for r in record])
    plan = np.array([r[2] for r in record])
    real = np.array([r[3] for r in record])
    xy = real[:, :, :2]
    n = xy.shape[1]
    pairs = list(itertools.combinations(range(n), 2))
    closest_of = lambda p: min(np.linalg.norm(p[i] - p[j]) for i, j in pairs) if pairs else np.nan
    closest = np.array([closest_of(p) for p in xy])
    planned_closest = min(closest_of(p) for p in plan)
    track = np.linalg.norm(xy - plan, axis=2)
    lines = [f"Flight '{mode}' with {n} drone(s): {len(ts)} samples over {ts[-1]:.1f} s",
             (f"  closest approach (real)   {np.nanmin(closest):.3f} m   (planned {planned_closest:.3f} m)" if pairs
              else "  closest approach          - (one drone only)"),
             f"  largest tracking error    {track.max():.3f} m   (drone {int(np.argmax(track.max(axis=0))) + 1}); mean {track.mean():.3f} m",
             f"  height                    {real[:, :, 2].min():.2f} - {real[:, :, 2].max():.2f} m"]
    if n == N:
        lines.append(f"  final cable error (real)  {cable_error(xy[-1]):.3f} m")
    if mode == "mission":
        carry = (ts >= cfg.T_ASSEMBLE) & (ts <= cfg.T_ASSEMBLE + cfg.T_MOVE)
        lag = np.linalg.norm(xy.mean(axis=1) - leader, axis=1)
        lines += [f"  max lag during the carry  {lag[carry].max() if carry.any() else float('nan'):.3f} m",
                  f"  final distance to B       {np.linalg.norm(xy[-1].mean(axis=0) - np.array(cfg.B)):.3f} m"]
    if mode == "circle":
        on_circle = (ts >= cfg.T_ASSEMBLE) & (ts <= cfg.T_ASSEMBLE + cfg.T_CIRCLE)
        lag = np.linalg.norm(xy.mean(axis=1) - leader, axis=1)
        lines += [f"  max lag on the circle     {lag[on_circle].max() if on_circle.any() else float('nan'):.3f} m",
                  f"  final distance to start   {np.linalg.norm(xy[-1].mean(axis=0) - circle_start()):.3f} m"]
    print("\n".join(lines))
    with open(name + ".txt", "w") as out:
        out.write("\n".join(lines) + "\n")
    header = "t," + ",".join(f"plan{i + 1}_x,plan{i + 1}_y,real{i + 1}_x,real{i + 1}_y,real{i + 1}_z" for i in range(n))
    rows = [np.concatenate([[t], np.column_stack([plan[k], real[k]]).ravel()]) for k, t in enumerate(ts)]
    np.savetxt(name + ".csv", np.array(rows), delimiter=",", header=header, comments="", fmt="%.4f")
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    for i in range(n):
        ax[0].plot(plan[:, i, 0], plan[:, i, 1], "--", color=f"C{i}", lw=1)
        ax[0].plot(xy[:, i, 0], xy[:, i, 1], color=f"C{i}", lw=1.3, label=f"drone {i + 1}")
        ax[2].plot(ts, track[:, i], color=f"C{i}", lw=1, label=f"drone {i + 1}")
    ax[0].set(title="Flown (solid) and planned (dashed) paths", xlabel="x [m]", ylabel="y [m]", aspect="equal")
    ax[1].plot(ts, closest)
    ax[1].axhline(cfg.REQ_D_MIN, color="C3", ls=":", label="required minimum")
    ax[1].axhline(0.15, color="C3", label="collision")
    ax[1].set(title="Closest distance between drones (real)", xlabel="time [s]", ylabel="[m]")
    ax[2].set(title="Distance from the planned position", xlabel="time [s]", ylabel="[m]")
    for a in ax:
        a.grid(True, alpha=0.3)
        a.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(name + ".png", dpi=120)
    print(f"saved {name}.csv, {name}.png and {name}.txt")


# ---------------------------------------------------------------------------
# Tested structure, with the set-points taken from the plan.

def run_formation_control_high_level(scf, idx, shared_state):
    """As in the tested script: every 50 ms, send this drone a go_to to its target if the target has moved.
    The target is the planned position at the current flight time (set by mission_leader_control)."""
    commander = scf.cf.high_level_commander
    last_pos = None
    while shared_state['running']:
        target_pos = setpoint(shared_state['plan'], idx, shared_state['t'])
        if last_pos is None or np.linalg.norm(target_pos - last_pos) > 0.01:
            commander.go_to(float(target_pos[0]), float(target_pos[1]), float(target_pos[2]), 0.0, GO_TO_DURATION, relative=False)
            last_pos = target_pos.copy()
        time.sleep(SETPOINT_PERIOD)


def mission_leader_control(shared_state, duration):
    """In place of figure8_leader_control: runs the flight clock for 'duration' seconds, keeps the virtual
    leader's position up to date, and records (time, leader, planned and real positions) every 50 ms;
    then stops every drone thread."""
    t0 = time.time()
    while shared_state['running'] and time.time() - t0 < duration:
        t = time.time() - t0
        shared_state['t'] = t
        leader = shared_state.get('leader')
        shared_state['pos'] = leader(t)[0] if leader else np.full(2, np.nan)
        plan = shared_state['plan']
        shared_state['record'].append((t, np.array(shared_state['pos']),
                                       np.array([setpoint(plan, i, t)[:2] for i in range(plan[1].shape[1])]),
                                       np.array(shared_state['real'], dtype=float)))
        time.sleep(SETPOINT_PERIOD)
    shared_state['running'] = False


def run_formation_sequence_high_level(scf, idx=0, shared_state=None):
    """As in the tested script: take off, run this drone's set-point thread, land. Drone 1 also runs the clock.
    If any drone fails (an error, or not airborne within READY_TIMEOUT), every drone stops and lands."""
    commander = scf.cf.high_level_commander
    t = None
    logconf = start_position_logging(scf, idx, shared_state)
    try:
        activate_mellinger_controller(scf, False)
        arm(scf)
        commander.takeoff(cfg.HEIGHT, 2.0)
        time.sleep(2.5)
        shared_state['ready'][idx] = True
        t_wait = time.time()
        while not all(shared_state['ready']) and shared_state['running']:
            if time.time() - t_wait > READY_TIMEOUT:      # another drone did not take off: stop everyone
                print(f"drone {idx + 1}: not all drones airborne after {READY_TIMEOUT:.0f} s, landing")
                shared_state['running'] = False
            time.sleep(0.01)                              # start the flight clock only when all are airborne
        t = threading.Thread(target=run_formation_control_high_level, args=(scf, idx, shared_state))
        t.start()
        if idx == 0:
            mission_leader_control(shared_state, shared_state['duration'])
    except Exception as error:
        print(f"drone {idx + 1}: {error!r}; stopping every drone")
        shared_state['running'] = False
        raise
    finally:
        if t is not None:
            t.join()
        commander.land(0.0, 2.0)
        time.sleep(2.0)
        logconf.stop()


def plot_plan(mode, ts, ps, filename):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 6))
    for i in range(ps.shape[1]):
        ax.plot(ps[:, i, 0], ps[:, i, 1], color=f"C{i}", label=f"drone {i + 1}")
        ax.plot(*ps[0, i], "o", color=f"C{i}")
    g = cfg.GEOFENCE
    ax.plot([-g, g, g, -g, -g], [-g, -g, g, g, -g], "r:", lw=1, label="geofence")
    ax.set(title=f"Planned flight: {mode} (o: start)", xlabel="x [m]", ylabel="y [m]", aspect="equal")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(filename, dpi=120)
    print(f"plan plotted in {filename}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["hover", "formation", "mission", "circle"], default="hover")
    parser.add_argument("--real", action="store_true", help="fly the real drones")
    args = parser.parse_args()
    uris_list = list(cfg.URIS)

    if not args.real:
        start = near_corners_start()
        if args.mode == "formation":
            start = start - np.array(cfg.A)                # a square around the middle of the room
        if args.mode == "circle":
            start = start - np.array(cfg.A) + circle_start()   # a square around the circle's start point
        print(f"DESK CHECK ONLY (nothing flies): mode '{args.mode}', simulated start near the corners (seed {cfg.SEED}).")
        problems = check_start(args.mode, start)
        ts, ps = plan_flight(args.mode, start)
        problems += check_plan(args.mode, ts, ps)
        for t in (0.0, 1.0, ts[-1]):
            print(f"  t = {t:5.1f} s  set-points: " + "  ".join(f"{i + 1}: ({setpoint((ts, ps), i, t)[0]:+.2f}, "
                                                              f"{setpoint((ts, ps), i, t)[1]:+.2f})" for i in range(N)))
        plot_plan(args.mode, ts, ps, f"day3_plan_{args.mode}.png")
        verdict = (f"Plan OK. To fly the real drones: python day3_hardware.py --mode {args.mode} --real" if not problems
                   else "Would NOT fly:\n  " + "\n  ".join(problems))
        print(verdict)
        with open(f"day3_plan_{args.mode}.txt", "w") as out:
            out.write(f"mode {args.mode}, start {np.round(start, 3).tolist()}\n{verdict}\n")
        raise SystemExit

    n_drones = len(uris_list)
    if args.mode != "hover" and n_drones != N:
        raise SystemExit(f"'{args.mode}' needs all {N} drones in URIS (found {n_drones}); 'hover' works with 1-{N}.")

    import cflib.crtp
    from cflib.crazyflie.swarm import CachedCfFactory
    from cflib.crazyflie.swarm import Swarm

    cflib.crtp.init_drivers()
    factory = CachedCfFactory(rw_cache='./cache')
    shared_state = {'t': 0.0, 'pos': np.array(cfg.A, dtype=float), 'running': True,
                    'ready': [False] * n_drones, 'plan': None, 'duration': 0.0,
                    'real': [(np.nan, np.nan, np.nan)] * n_drones, 'record': [], 'leader': leader_for(args.mode)}
    with Swarm(set(uris_list), factory=factory) as swarm:
        print("resetting estimators")
        swarm.reset_estimators()
        positions = swarm.get_estimated_positions()
        start = np.array([[positions[uri].x, positions[uri].y] for uri in uris_list])
        print("start positions:", np.round(start, 2).tolist())
        problems = check_start(args.mode, start)
        ts, ps = plan_flight(args.mode, start)
        problems += check_plan(args.mode, ts, ps)
        if problems:
            raise SystemExit("Not taking off:\n  " + "\n  ".join(problems))
        shared_state['plan'], shared_state['duration'] = (ts, ps), ts[-1]
        input(f"REAL FLIGHT, mode '{args.mode}', {ts[-1]:.0f} s. Area clear, kill switch ready? Press Enter ")
        args_dict = {uri: (i,) for i, uri in enumerate(uris_list)}
        try:
            print("running formation control")
            swarm.parallel_safe(lambda scf, idx: run_formation_sequence_high_level(scf, idx, shared_state),
                                args_dict=args_dict)
            print("disarming Crazyflies")
            swarm.parallel_safe(disarm)
        except KeyboardInterrupt:
            print("KeyboardInterrupt: landing and disarming all Crazyflies.")
            shared_state['running'] = False
            swarm.parallel_safe(land)
            swarm.parallel_safe(disarm)
        finally:
            summarise_flight(args.mode, shared_state['record'], f"day3_flight_{args.mode}_{time.strftime('%H%M%S')}")
