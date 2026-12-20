"""COLD'26 Day 1 - Joint step

Needs both teams' finished files in this folder, and every graph from Team 1's P1 in GRAPHS (common.py).
Run:   python day1_joint.py
"""
import numpy as np
import matplotlib.pyplot as plt
from common import GRAPHS, neighbours, random_start, formation_error
from day1_team1_graphs import laplacian, eigenvalues
from day1_team2_simulator import simulate, formation_control

K = 1.0 
SEED = 1
T_END = 12.0




def main():
    if not GRAPHS:
        print("GRAPHS in common.py is empty: add Team 1's graphs first.")
        return
    p0 = random_start(SEED)
    fig, ax = plt.subplots(figsize=(8, 5))
    print(f"k = {K}, seed = {SEED}")
    head = f"{'graph':<12}{'lambda_2':>10}{'pred. rate k*lambda_2':>24}"
    print(head)
    for name, edges in GRAPHS.items():
        lam2 = eigenvalues(laplacian(edges))[1]
        nbrs = neighbours(edges)
        ts, ps = simulate(lambda p: formation_control(p, nbrs, K), p0, T_END)
        err = np.array([formation_error(p) for p in ps])
        ax.semilogy(ts, err, label=f"{name}  ($\\lambda_2$ = {lam2:.2f})")
        line = f"{name:<12}{lam2:>10.3f}{K * lam2:>24.3f}"
        print(line)
    ax.axhspan(1e-3, 1e-1, color="gray", alpha=0.1, label="fit the slope here")
    ax.set(xlabel="time [s]", ylabel="formation error [m]", ylim=(1e-16, 10),
           title=f"Formation error on every graph (k = {K}, same start)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig("day1_joint.png", dpi=120)
    plt.show()


if __name__ == "__main__":
    main()
