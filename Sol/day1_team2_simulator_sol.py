"""COLD'26 Day 1 - Team 2: Simulator and the formation law.

Write the functions marked TODO and the ring's edge list, then run:
    python day1_team2_simulator.py
For C5 and the open questions, change K and SEED below and run again.
"""
import numpy as np
import matplotlib.pyplot as plt
from common import H, neighbours, random_start, formation_error

K = 1.0       
SEED = 1      
DT = 0.01     
T_END = 20.0  

RING = [(0, 1), (1, 2), (2, 3), (3, 0)]


def euler_step(p, u, dt):
    """C1. Return the positions after one forward-Euler step of p_dot = u. p and u have shape (4, 2)."""
    return p + dt * u


def simulate(controller, p_init, t_end, dt=DT):
    """C1. Simulate the drones from p_init until t_end. controller(p) returns the commands u, shape (4, 2).
    Returns the times, shape (T,), and the positions, shape (T, 4, 2), including the start."""
    p = np.array(p_init, dtype=float)       
    n_steps = int(round(t_end / dt))        
    ts = np.zeros(n_steps + 1)
    ps = np.zeros((n_steps + 1, *p.shape))
    ps[0] = p                               
    for m in range(n_steps):
        u = controller(p)                   
        p = euler_step(p, u, dt)            
        ts[m + 1] = (m + 1) * dt
        ps[m + 1] = p
    return ts, ps


def go_to_goal(p, goals, k):
    """C2. Part A baseline: each drone flies to its own goal, u_i = -k (p_i - g_i)."""
    return -k * (p - goals)


def formation_control(p, nbrs, k, offsets=H):
    """C3. Part B formation law for any graph. nbrs[i] lists drone i's neighbours.
    Drone i may use only the relative positions p_j - p_i of its neighbours."""
    u = np.zeros_like(p, dtype=float)
    for i in range(len(p)):
        for j in nbrs[i]:
            u[i] += k * ((p[j] - p[i]) - (offsets[j] - offsets[i]))
    return u


def time_below(ts, err, threshold):
    """C5. Return the first time after which err stays below threshold, or None if it never does."""
    err = np.asarray(err, dtype=float)
    bad = np.where(~(err < threshold))[0]
    if len(bad) == 0:
        return ts[0]            # it was below the threshold the whole time
    last_bad = bad[-1]          # last sample that is NOT below the threshold
    if last_bad == len(err) - 1:
        return None             # still not below at the very end: never settles
    return ts[last_bad + 1]     # the first time after which it stays below


def plot_paths(ax, ps, title, goals=None):
    for i in range(ps.shape[1]):
        ax.plot(ps[:, i, 0], ps[:, i, 1], lw=1)
        ax.plot(*ps[0, i], "o", ms=5, color=f"C{i}")
        ax.plot(*ps[-1, i], "s", ms=6, mfc="none", color=f"C{i}")
        ax.annotate(str(i), ps[-1, i], textcoords="offset points", xytext=(5, 5))
        if goals is not None:
            ax.plot(*goals[i], "x", ms=10, mew=2, color=f"C{i}")
    if goals is not None:
        loop = np.vstack([goals, goals[:1]])
        ax.plot(loop[:, 0], loop[:, 1], "k--", lw=0.8, alpha=0.5)
    ax.set(title=title, xlabel="x [m]", ylabel="y [m]", xlim=(-2, 2), ylim=(-2, 2), aspect="equal")


def gain_study(gains=(0.5, 1.0, 2.0), seeds=(1, 2, 3), threshold=1e-3):
    """C5 helper. Time for the formation error to stay below 1 mm on the ring, for several
    gains and seeds. Prediction from theory: error ~ exp(-k*lambda_2*t), so t ~ ln(e0/1e-3)/(k*lambda_2),
    i.e. the time is proportional to 1/k (halve the time when k doubles)."""
    nbrs = neighbours(RING)
    print("\nC5: time for formation error < 1 mm on the ring (lambda_2 = 2)")
    print(f"{'k':>5}" + "".join(f"{'seed ' + str(s):>10}" for s in seeds) + f"{'k*time (seed 1)':>18}")
    for k in gains:
        row = []
        for s in seeds:
            ts, ps = simulate(lambda p: formation_control(p, nbrs, k), random_start(s), T_END)
            err = np.array([formation_error(p) for p in ps])
            row.append(time_below(ts, err, threshold))
        print(f"{k:>5}" + "".join(f"{t:>10.2f}" for t in row) + f"{k * row[0]:>18.2f}")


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
    gain_study()
    main()