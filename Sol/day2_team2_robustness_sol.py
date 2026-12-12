"""COLD'26 Day 2 - Team 2: Gusts and failures.

Write the five functions that raise NotImplementedError (C1-C5), then run:   python day2_team2_robustness.py

Drones are labelled 1-4 (anticlockwise from the bottom-left corner). In the code, drone n is index n-1
in every array, list and edge list: e.g. b = [1, 0, 0, 0] means only drone 1 sees the leader.
"""
import itertools
import numpy as np
import matplotlib.pyplot as plt
from common import N, H, GRAPHS, neighbours, random_start, cable_error
from day1_team1_graphs_sol import laplacian, eigenvalues
from day1_team2_simulator_sol import euler_step, formation_control, time_below

DT = 0.01
K = 1.0


def gust(p, drone, push):
    """C1. Return a copy of p with drone 'drone' displaced by 'push'. Do not change p itself."""
    # Hint: copy first (np.array(p, dtype=float) makes a new array), then add push to row 'drone'.
    q = np.array(p, dtype=float)      # a real copy, so the caller's p is untouched
    q[drone] += np.asarray(push, dtype=float)
    return q


def neighbours_without(edges, failed, n=N):
    """C2. Return the neighbour lists after drone 'failed' has lost all its links (original numbering)."""
    # Hint: keep only the edges that do not touch 'failed', then call neighbours(...) from common.py.
    #       The numbering stays the same and the failed drone gets an empty list.
    kept = [(i, j) for i, j in edges if i != failed and j != failed]   # drop every link touching 'failed'
    return neighbours(kept, n)        # 'failed' appears in no edge, so its list is empty


def simulate_events(p_init, edges, t_end, gusts=(), failure=None, k=K, dt=DT):
    """C3. Formation law with gusts [(time, drone, push), ...] and at most one failure (time, drone).
    A failed drone stops where it is and loses its links.
    Returns times (T,) and positions (T, 4, 2)."""
    # Hints:
    # - Start from the loop of Day 1's simulate, with t = m * dt at the start of each step.
    # - At the start of a step, apply every gust whose time has come (use your gust).
    # - Once t reaches the failure time, switch to neighbours_without(...) and set the failed drone's
    #   command to zero from then on.
    p = np.array(p_init, dtype=float)
    nbrs = neighbours(edges)
    pending = sorted(gusts, key=lambda g: g[0])      # gusts in time order
    failed = None
    n_steps = int(round(t_end / dt))
    ts = np.zeros(n_steps + 1)
    ps = np.zeros((n_steps + 1, *p.shape))
    ps[0] = p
    for m in range(n_steps):
        t = m * dt                                   # time at the START of this step
        while pending and pending[0][0] <= t + 1e-12:   # apply every gust whose time has come
            _, drone, push = pending.pop(0)
            p = gust(p, drone, push)
        if failure is not None and failed is None and t >= failure[0] - 1e-12:
            failed = failure[1]                      # from now on this drone is dead
            nbrs = neighbours_without(edges, failed)
        u = formation_control(p, nbrs, k)
        if failed is not None:
            u[failed] = 0.0                          # a failed drone stops where it is
        p = euler_step(p, u, dt)
        ts[m + 1] = (m + 1) * dt
        ps[m + 1] = p
    return ts, ps


def cable_error_among(p, drones):
    """Cable error over the listed drones only."""
    return max(abs(np.linalg.norm(p[i] - p[j]) - np.linalg.norm(H[i] - H[j]))
               for i, j in itertools.combinations(drones, 2))


def experiment_c4(push=(0.0, 0.3), t_push=1.0, t_end=25.0):
    """C4. For every graph, start from a finished square (H) and push drone 3, then drone 1, by 'push' at t_push.
    Print the time from the push until the cable error stays below 1 mm, and where the square's centre ends up."""
    # Hints:
    # - One run is one call to your simulate_events(...) with gusts=[(time, drone index, push)].
    #   Drone 3 is index 2 and drone 1 is index 0.
    # - cable_error(p) from common.py gives the error of one frame: build an array over every frame.
    # - time_below(ts, err, threshold) from Day 1 finds when an error stays below a threshold.
    #   Use only the frames after the push, and measure the time from the push.
    # - The square's centre is the mean of the four positions in the last frame. Compare it with P1.
    # - Optional: plot the cable error against time on a log scale (plt.semilogy) for every graph.
    push = np.array(push)
    ln_ratio = np.log(np.linalg.norm(push) / 1e-3)
    print(f"C4: push ({push[0]:.1f}, {push[1]:.1f}) m at t = {t_push} s on a finished square (k = {K})")
    print(f"{'graph':<10}{'lambda_2':>9}{'pred [s]':>10}{'push on 3 [s]':>15}{'push on 1 [s]':>15}"
          f"{'centre after push on 3':>26}")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for name, edges in GRAPHS.items():
        lam2 = eigenvalues(laplacian(edges))[1]
        pred = ln_ratio / (K * lam2)                 # P2: error shrinks like exp(-k lam2 t)
        times, centres = [], []
        for ax, drone in zip(axes, (2, 0)):          # drone 3 = index 2, drone 1 = index 0
            ts, ps = simulate_events(H, edges, t_end, gusts=[(t_push, drone, tuple(float(x) for x in push))])
            err = np.array([cable_error(p) for p in ps])
            after = ts > t_push + 1e-9               # only frames after the push
            t_ok = time_below(ts[after], err[after], 1e-3)
            times.append(None if t_ok is None else t_ok - t_push)
            centres.append(ps[-1].mean(axis=0))      # the offsets H average to 0, so this is the centre
            ax.semilogy(ts, np.clip(err, 1e-9, None), label=name)
            ax.set(title=f"push on drone {drone + 1}", xlabel="time [s]")
        fmt = lambda x: "never" if x is None else f"{x:.2f}"
        print(f"{name:<10}{lam2:>9.3f}{pred:>10.2f}{fmt(times[0]):>15}{fmt(times[1]):>15}"
              f"{str(np.round(centres[0], 3)):>26}")
    print(f"  P1 prediction for the final centre: push/4 = {push / 4}")
    axes[0].set_ylabel("cable error [m]")
    for ax in axes:
        ax.axhline(1e-3, color="gray", ls=":", lw=1)
        ax.grid(True, which="both", alpha=0.3)
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig("day2_team2_c4.png", dpi=120)


def experiment_c5(seed=1, t_fail=2.0, t_end=25.0):
    """C5. For every graph and every drone, start from random_start(seed) and fail that drone at t_fail.
    Print the final cable error among the three remaining drones."""
    # Hints:
    # - One run is one call to your simulate_events(...) with failure=(time, drone index).
    # - cable_error_among(p, drones) measures only the drones you list: leave the failed drone out.
    # - A clearly non-zero final error means the remaining drones could not form their part
    #   of the square. Compare with P3.
    # - Why is the failure at t = 2 s, while the drones are still forming the square,
    #   and not after the square is finished?
    p_init = random_start(seed)
    print(f"C5: seed {seed}, drone fails at t = {t_fail} s; final cable error among the other three [m]")
    print(f"{'graph':<10}" + "".join(f"{'drone ' + str(i + 1) + ' fails':>15}" for i in range(N)))
    for name, edges in GRAPHS.items():
        row = []
        for f in range(N):
            ts, ps = simulate_events(p_init, edges, t_end, failure=(t_fail, f))
            rest = [i for i in range(N) if i != f]
            row.append(cable_error_among(ps[-1], rest))
        # a value above 1 mm means the remaining drones did NOT manage to form their part of the square
        print(f"{name:<10}" + "".join(f"{e:>15.4f}" for e in row))


if __name__ == "__main__":
    for experiment in (experiment_c4, experiment_c5):
        try:
            experiment()
        except NotImplementedError as missing:
            print(missing)
    plt.show()