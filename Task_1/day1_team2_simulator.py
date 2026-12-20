"""COLD'26 Day 1 - Team 2: Simulator and the formation law.

Write the functions marked TODO and the ring's edge list, then run:
    python day1_team2_simulator.py
For C5 and the open questions, change K and SEED below and run again.
"""
import numpy as np
import matplotlib.pyplot as plt
from common import H, neighbours, random_start, formation_error

K = 1.0       # gain k, to be editted for c5
SEED = 1      # fixes the random start (same seed -> same start), to be editted for c5
DT = 0.01     # time step [s]
T_END = 20.0  # length of each run [s]

RING = [(0, 1), (1, 2), (2, 3), (3, 0)]   # write the edge list of the ring


def euler_step(p, u, dt):
    """C1. Return the positions after one forward-Euler step of p_dot = u. p and u have shape (4, 2)."""
    return p + dt * u


def simulate(controller, p_init, t_end, dt=DT):
    """C1. Simulate the drones from p_init until t_end. controller(p) returns the commands u, shape (4, 2).
    Returns the times, shape (T,), and the positions, shape (T, 4, 2), including the start."""
    n_steps = int(round(t_end / dt))
    p = np.array(p_init, dtype=float)
    ts = [0.0]
    ps = [p.copy()]
    for m in range(n_steps):
        u = controller(p)
        p = euler_step(p, u, dt)
        ts.append((m + 1) * dt)
        ps.append(p.copy())
    return np.array(ts), np.array(ps)


def go_to_goal(p, goals, k):
    """C2. Part A baseline: each drone flies to its own goal, u_i = -k (p_i - g_i)."""
    return -k * (p - goals)


def formation_control(p, nbrs, k, offsets=H):
    """C3. Part B formation law for any graph. nbrs[i] lists drone i's neighbours.
    Drone i may use only the relative positions p_j - p_i of its neighbours."""
    u = np.zeros_like(p, dtype=float)
    for i in range(len(p)):
        for j in nbrs[i]:
            rel_pos = p[j] - p[i]
            rel_off = offsets[j] - offsets[i]
            u[i] += k * (rel_pos - rel_off)
    return u


def time_below(ts, err, threshold):
    """C5. Return the first time after which err stays below threshold, or None if it never does."""
    above = np.where(err >= threshold)[0]
    if len(above) == 0:
        return float(ts[0])
    last_above = int(above[-1])
    if last_above == len(ts) - 1:
        return None
    return float(ts[last_above + 1])


def plot_paths(ax, ps, title, goals=None):
    for i in range(ps.shape[1]):
        ax.plot(ps[:, i, 0], ps[:, i, 1], lw=1)
        ax.plot(*ps[0, i], "o", ms=5, color=f"C{i}")
        ax.plot(*ps[-1, i], "s", ms=6, mfc="none", color=f"C{i}")
        ax.annotate(str(i), ps[-1, i], textcoords="offset points", xytext=(5, 5))
        if goals is not None:
            ax.plot(*goals[i], "x", ms=10, mew=2, color=f"C{i}")
    if goals is not None:
        # dashed outline of the desired square, drone order 0-1-2-3-0
        loop = np.vstack([goals, goals[:1]])
        ax.plot(loop[:, 0], loop[:, 1], "k--", lw=0.8, alpha=0.5)
    ax.set(title=title, xlabel="x [m]", ylabel="y [m]", xlim=(-2, 2), ylim=(-2, 2), aspect="equal")


def main():
    if not RING:
        print("Write the edge list RING first.")
        return
    p0 = random_start(SEED)
    nbrs = neighbours(RING)

    tsA, psA = simulate(lambda p: go_to_goal(p, H, K), p0, T_END)
    with np.errstate(over="ignore", invalid="ignore"):
        tsB, psB = simulate(lambda p: formation_control(p, nbrs, K), p0, T_END)
        errB = np.array([formation_error(p) if np.all(np.isfinite(p)) else np.inf for p in psB])

    print(f"k = {K}, seed = {SEED}, dt = {DT} s")
    if not np.all(np.isfinite(psB[-1])) or errB[-1] > 1e3:
        print("Part B: the positions grew without bound (the run diverged).")
    else:
        print(f"Part B: centre of the finished square = ({psB[-1, :, 0].mean():.3f}, {psB[-1, :, 1].mean():.3f}) m")
        t1 = time_below(tsB, errB, 1e-3)
        print("Part B: time to  Formation error < 1 mm = " + (f"{t1:.2f} s" if t1 is not None else f"not reached in {T_END} s"))

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))
    plot_paths(ax[0], psA, "Part A: each drone to its own goal", goals=H)
    if np.all(np.isfinite(psB[-1])) and errB[-1] < 1e3:
        plot_paths(ax[1], psB, "Part B: formation law being maintained", goals=H)
    else:
        ax[1].set_title("Part B: diverged")
    fig.suptitle("o start, □ finish, × desired goal")
    fig.tight_layout()
    fig.savefig(f"day1_team2_k{K}_seed{SEED}.png", dpi=120)
    plt.show()


if __name__ == "__main__":
    main()
