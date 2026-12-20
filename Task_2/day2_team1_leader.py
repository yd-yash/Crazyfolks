"""COLD'26 Day 2 - Team 1: Following a virtual leader.

Write the four functions that raise NotImplementedError (C1 leader_path, C2 leader_control,
C3 carry, C4 slowest_rate), then run:
    python day2_team1_leader.py
Change the settings below to try other cases.

Drones are labelled 1-4 (anticlockwise from the bottom-left corner). In the code, drone n is index n-1
in every array, list and edge list: e.g. b = [1, 0, 0, 0] means only drone 1 sees the leader.
"""
import numpy as np
import matplotlib.pyplot as plt
from common import H, GRAPHS, neighbours, cable_error
from day1_team1_graphs import laplacian, eigenvalues
from day1_team2_simulator import euler_step

A = np.array([-1.0, -1.0])   # pick-up
B = np.array([1.0, 1.0])     # drop-off
T_MOVE = 15.0                # duration of the carry [s]
DT = 0.01
K, K0 = 1.0, 1.0
CHECK_GRAPH = "paw"         # C4: the graph on which to check your choice with a carry without feedforward


def leader_path(t):
    """C1. Return the leader's position p0(t) and velocity p0_dot(t); it stays at B after T_MOVE."""
    tau = float(np.clip(t / T_MOVE, 0.0, 1.0))
    s = 0.5 * (1.0 - np.cos(np.pi * tau))
    s_dot = 0.5 * (np.pi / T_MOVE) * np.sin(np.pi * tau) if 0.0 <= t < T_MOVE else 0.0
    p0 = A + s * (B - A)
    p0_dot = s_dot * (B - A)
    return p0, p0_dot


def leader_control(p, t, nbrs, b, k=K, k0=K0, feedforward=True, offsets=H):
    """C2. Return the commands of the leader law. b[i] = 1 if drone i sees the leader."""
    p0, p0_dot = leader_path(t)
    u = np.zeros_like(p, dtype=float)
    for i in range(len(p)):
        if feedforward:
            u[i] += p0_dot
        for j in nbrs[i]:
            u[i] += k * ((p[j] - p[i]) - (offsets[j] - offsets[i]))
        u[i] -= k0 * b[i] * (p[i] - p0 - offsets[i])
    return u


def slowest_rate(edges, b, k=K, k0=K0):
    """C4. Return the smallest eigenvalue of k L + k0 B, where B = diag(b). Use your Day 1 functions."""
    M = k * laplacian(edges) + k0 * np.diag(b)
    return float(eigenvalues(M)[0])


def carry(edges, b, feedforward=True, t_end=T_MOVE, k=K, k0=K0):
    """C3. Carry the square from A to B, starting in place at A (p = A + H), using leader_control.
    Return the times, the positions, the lag and the cable error at every step, where
    lag = distance from the leader to the square's centre, the mean of (p_i - h_i),
    cable error = cable_error(p) from common.py."""
    nbrs = neighbours(edges)
    p = A + H
    n_steps = int(round(t_end / DT))
    ts = [0.0]
    ps = [p.copy()]
    lags = [float(np.linalg.norm((p - H).mean(axis=0) - leader_path(0.0)[0]))]
    cabs = [float(cable_error(p))]
    for m in range(n_steps):
        t = m * DT
        u = leader_control(p, t, nbrs, b, k=k, k0=k0, feedforward=feedforward)
        p = euler_step(p, u, DT)
        t_next = (m + 1) * DT
        ts.append(t_next)
        ps.append(p.copy())
        lags.append(float(np.linalg.norm((p - H).mean(axis=0) - leader_path(t_next)[0])))
        cabs.append(float(cable_error(p)))
    return np.array(ts), np.array(ps), np.array(lags), np.array(cabs)



def experiment_c3(graph="ring"):
    cases = [("all four", [1, 1, 1, 1], True), ("all four", [1, 1, 1, 1], False),
             ("drone 1 only", [1, 0, 0, 0], True), ("drone 1 only", [1, 0, 0, 0], False)]
    print(f"C3: four carries on the {graph}")
    print(f"{'sees leader':<14}{'feedforward':<13}{'max lag [m]':>12}{'max cable error [m]':>21}")
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    for ax, (label, b, ff) in zip(axes, cases):
        ts, ps, lag, cab = carry(GRAPHS[graph], b, ff)
        print(f"{label:<14}{'on' if ff else 'off':<13}{lag.max():>12.3f}{cab.max():>21.3f}")
        path = np.array([leader_path(t)[0] for t in ts])
        ax.plot(path[:, 0], path[:, 1], "k--", lw=1, label="leader")
        for i in range(4):
            ax.plot(ps[:, i, 0], ps[:, i, 1], lw=1)
        for snap in range(0, len(ts), len(ts) // 5):
            q = ps[snap][[0, 1, 2, 3, 0]]
            ax.plot(q[:, 0], q[:, 1], color="gray", lw=0.6)
        ax.set(title=f"{label}, feedforward {'on' if ff else 'off'}", xlim=(-2, 2), ylim=(-2, 2), aspect="equal")
    fig.tight_layout()
    fig.savefig("day2_team1_carries.png", dpi=120)


def experiment_c4():
    print("\nC4: smallest eigenvalue of kL + k0 B when only one drone sees the leader")
    print(f"{'graph':<12}" + "".join(f"{'drone ' + str(i+1):>10}" for i in range(4)))
    for name, edges in GRAPHS.items():
        rates = [slowest_rate(edges, np.eye(4)[i]) for i in range(4)]
        print(f"{name:<12}" + "".join(f"{r:>10.3f}" for r in rates))


def experiment_c4_check(graph=CHECK_GRAPH):
    """C4 check: carry without feedforward on one graph, once for each choice of the drone that sees the leader."""
    print(f"\nC4 check on the {graph}: only one drone sees the leader, feedforward off")
    print(f"{'sees leader':<14}{'smallest eigenvalue':>21}{'max lag [m]':>13}{'max cable error [m]':>21}")
    edges = GRAPHS[graph]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i in range(4):
        b = np.eye(4)[i]
        ts, ps, lag, cab = carry(edges, b, feedforward=False)
        print(f"{'drone ' + str(i + 1):<14}{slowest_rate(edges, b):>21.3f}{lag.max():>13.3f}{cab.max():>21.3f}")
        ax.plot(ts, lag, label=f"drone {i + 1} sees the leader")
    ax.set(xlabel="time [s]", ylabel="lag [m]", title=f"C4 check on the {graph}: lag without feedforward")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig("day2_team1_c4_check.png", dpi=120)


if __name__ == "__main__":
    for experiment in (experiment_c3, experiment_c4, experiment_c4_check):
        try:
            experiment()
        except NotImplementedError as missing:
            print(missing)
    plt.show()
