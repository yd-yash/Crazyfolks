"""COLD'26 Day 2 - Joint step: a carry that goes wrong.

Needs both teams' finished Day 2 files in this folder.
    python day2_joint.py        runs J1.

Drones are labelled 1-4 (anticlockwise from the bottom-left corner). In the code, drone n is index n-1
in every array, list and edge list: e.g. b = [1, 0, 0, 0] means only drone 1 sees the leader.
"""
import itertools
import numpy as np
import matplotlib.pyplot as plt
from common import N, H, GRAPHS, neighbours
from day1_team2_simulator import euler_step
from day2_team1_leader import leader_path, leader_control, A, B, T_MOVE, DT
from day2_team2_robustness import gust, neighbours_without

GUST = (5.0, 2, (0.0, 0.3))   # (time, drone index, push): drone 3
T_FAIL = 9.0
T_END = 30.0


def cable_error_among(p, drones):
    return max(abs(np.linalg.norm(p[i] - p[j]) - np.linalg.norm(H[i] - H[j]))
               for i, j in itertools.combinations(drones, 2))


def carry_with_events(edges, b, gusts=(), failure=None, feedforward=True, t_end=T_END):
    """Leader law (Team 1) with gusts and one failure (Team 2). failure = (time, drone).
    A failed drone stops, loses its links and no longer sees the leader."""
    b = np.array(b, dtype=float)
    nbrs = neighbours(edges)
    pending = sorted(gusts, key=lambda g: g[0])
    failed = None
    p = A + H
    ts, ps, working = [0.0], [p.copy()], [list(range(N))]
    for m in range(int(round(t_end / DT))):
        t = m * DT
        while pending and pending[0][0] <= t + 1e-12:
            _, drone, push = pending.pop(0)
            p = gust(p, drone, push)
        if failure is not None and failed is None and t >= failure[0] - 1e-12:
            failed = failure[1]
            nbrs = neighbours_without(edges, failed)
            b[failed] = 0.0
        u = leader_control(p, t, nbrs, b, feedforward=feedforward)
        if failed is not None:
            u[failed] = 0.0
        p = euler_step(p, u, DT)
        ts.append((m + 1) * DT)
        ps.append(p.copy())
        working.append([i for i in range(N) if i != failed])
    return np.array(ts), np.array(ps), working


def summary(ts, ps, working):
    cab = np.array([cable_error_among(p, w) for p, w in zip(ps, working)])
    w = working[-1]
    centre = (ps[-1][w] - H[w]).mean(axis=0)
    off = np.array([np.linalg.norm((p[wk] - H[wk]).mean(axis=0) - leader_path(t)[0])
                    for t, p, wk in zip(ts, ps, working)])
    return cab, off, np.linalg.norm(centre - B)


def j1():
    print("J1: ring, only drone 1 sees the leader, gust on drone 3 at 5 s, drone 1 fails at 9 s")
    ts, ps, working = carry_with_events(GRAPHS["ring"], [1, 0, 0, 0], gusts=[GUST], failure=(T_FAIL, 0))
    cab, off, to_b = summary(ts, ps, working)
    print(f"  max cable error {cab.max():.3f} m, final cable error {cab[-1]:.4f} m, centre to B {to_b:.3f} m")
    print(f"  failed drone 1 stopped at ({ps[-1][0][0]:.2f}, {ps[-1][0][1]:.2f})")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    path = np.array([leader_path(t)[0] for t in ts])
    ax[0].plot(path[:, 0], path[:, 1], "k--", lw=1, label="leader")
    for i in range(N):
        ax[0].plot(ps[:, i, 0], ps[:, i, 1], lw=1, label=f"drone {i + 1}")
    ax[0].set(title="J1: paths", xlim=(-2, 2), ylim=(-2, 2), aspect="equal")
    ax[0].legend(frameon=False, fontsize=8)
    ax[1].semilogy(ts, np.clip(cab, 1e-8, None), label="cable error")
    ax[1].semilogy(ts, np.clip(off, 1e-8, None), label="centre to leader")
    for tv, lab in [(GUST[0], "gust"), (T_FAIL, "failure")]:
        ax[1].axvline(tv, color="gray", ls=":", lw=1)
        ax[1].text(tv, 0.5, lab, rotation=90, va="top", fontsize=8)
    ax[1].set(xlabel="time [s]", ylabel="[m]", title="J1: errors", ylim=(1e-6, 2))
    ax[1].grid(True, which="both", alpha=0.3)
    ax[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig("day2_joint_J1.png", dpi=120)


if __name__ == "__main__":
    j1()
    plt.show()
