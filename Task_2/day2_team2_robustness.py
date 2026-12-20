"""COLD'26 Day 2 - Team 2: Gusts and failures.

Write the five functions that raise NotImplementedError (C1-C5), then run:   python day2_team2_robustness.py

Drones are labelled 1-4 (anticlockwise from the bottom-left corner). In the code, drone n is index n-1
in every array, list and edge list: e.g. b = [1, 0, 0, 0] means only drone 1 sees the leader.
"""
import itertools
import numpy as np
import matplotlib.pyplot as plt
from common import N, H, GRAPHS, neighbours, random_start, cable_error
from day1_team2_simulator import euler_step, formation_control, time_below

DT = 0.01
K = 1.0


def gust(p, drone, push):
    """C1. Return a copy of p with drone 'drone' displaced by 'push'. Do not change p itself."""
    p_new = np.array(p, dtype=float, copy=True)
    p_new[drone] += np.asarray(push, dtype=float)
    return p_new


def neighbours_without(edges, failed, n=N):
    """C2. Return the neighbour lists after drone 'failed' has lost all its links (original numbering)."""
    filtered = [(i, j) for i, j in edges if i != failed and j != failed]
    return neighbours(filtered, n=n)


def simulate_events(p_init, edges, t_end, gusts=(), failure=None, k=K, dt=DT):
    """C3. Formation law with gusts [(time, drone, push), ...] and at most one failure (time, drone).
    A failed drone stops where it is and loses its links.
    Returns times (T,) and positions (T, 4, 2)."""
    nbrs = neighbours(edges)
    pending = sorted(gusts, key=lambda g: g[0])
    failed = None
    p = np.array(p_init, dtype=float, copy=True)
    ts, ps = [0.0], [p.copy()]
    for m in range(int(round(t_end / dt))):
        t = m * dt
        while pending and pending[0][0] <= t + 1e-12:
            _, drone, push = pending.pop(0)
            p = gust(p, drone, push)
        if failure is not None and failed is None and t >= failure[0] - 1e-12:
            failed = failure[1]
            nbrs = neighbours_without(edges, failed)
        u = formation_control(p, nbrs, k)
        if failed is not None:
            u[failed] = 0.0
        p = euler_step(p, u, dt)
        ts.append((m + 1) * dt)
        ps.append(p.copy())
    return np.array(ts), np.array(ps)


def cable_error_among(p, drones):
    """Cable error over the listed drones only."""
    return max(abs(np.linalg.norm(p[i] - p[j]) - np.linalg.norm(H[i] - H[j]))
               for i, j in itertools.combinations(drones, 2))


def experiment_c4(push=(0.0, 0.3), t_push=1.0, t_end=25.0):
    """C4. For every graph, start from a finished square (H) and push drone 3, then drone 1, by 'push' at t_push.
    Print the time from the push until the cable error stays below 1 mm, and where the square's centre ends up."""
    print("C4: gust experiment (push=(0.0, 0.3) m at t=1.0 s)")
    print(f"{'graph':<12}{'push on 3 [s]':>15}{'push on 1 [s]':>15}  {'final centre (push 3)':<24}{'final centre (push 1)'}")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, edges in GRAPHS.items():
        results = {}
        for drone_idx in (2, 0):
            ts, ps = simulate_events(H, edges, t_end, gusts=[(t_push, drone_idx, push)])
            cab = np.array([cable_error(p) for p in ps])
            mask = ts >= t_push - 1e-12
            t_rec = time_below(ts[mask] - t_push, cab[mask], 1e-3)
            centre = ps[-1].mean(axis=0)
            results[drone_idx] = (t_rec, centre, ts, cab)
        t3, c3, ts3, cab3 = results[2]
        t1, c1, _, _ = results[0]
        t3_str = f"{t3:.2f}" if t3 is not None else "N/A"
        t1_str = f"{t1:.2f}" if t1 is not None else "N/A"
        print(f"{name:<12}{t3_str:>15}{t1_str:>15}  ({c3[0]:+.3f}, {c3[1]:+.3f})        ({c1[0]:+.3f}, {c1[1]:+.3f})")
        ax.semilogy(ts3, np.clip(cab3, 1e-8, None), label=name)
    ax.set(xlabel="time [s]", ylabel="cable error [m]", title="C4: cable error after gust on drone 3", ylim=(1e-6, 1.0))
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig("day2_team2_gusts.png", dpi=120)


def experiment_c5(seed=1, t_fail=2.0, t_end=25.0):
    """C5. For every graph and every drone, start from random_start(seed) and fail that drone at t_fail.
    Print the final cable error among the three remaining drones."""
    print("\nC5: failure experiment (fail each drone at t=2.0 s from random_start(1))")
    print(f"{'graph':<12}" + "".join(f"{'fail ' + str(i+1):>12}" for i in range(N)))
    p0 = random_start(seed)
    for name, edges in GRAPHS.items():
        errs = []
        for failed in range(N):
            ts, ps = simulate_events(p0, edges, t_end, failure=(t_fail, failed))
            remaining = [i for i in range(N) if i != failed]
            errs.append(cable_error_among(ps[-1], remaining))
        print(f"{name:<12}" + "".join(f"{e:>12.4f}" for e in errs))


if __name__ == "__main__":
    for experiment in (experiment_c4, experiment_c5):
        try:
            experiment()
        except NotImplementedError as missing:
            print(missing)
    plt.show()
