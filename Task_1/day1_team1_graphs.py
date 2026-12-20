"""COLD'26 Day 1 - Team 1: Graphs and the Laplacian.

Write the four functions marked TODO, add your graphs to GRAPHS in
common.py, then run:   python day1_team1_graphs.py
"""
import numpy as np
from common import N, GRAPHS


def adjacency_matrix(edges, n=N):
    """C1. Return the adjacency matrix A of the graph given by the edge list."""
    A = np.zeros((n, n), dtype=float)
    for i, j in edges:
        A[i, j] = 1.0
        A[j, i] = 1.0
    return A


def laplacian(edges, n=N):
    """C2. Return the graph Laplacian L."""
    A = adjacency_matrix(edges, n=n)
    D = np.diag(A.sum(axis=1))
    return D - A


def eigenvalues(L):
    """C3. Return the eigenvalues of L, sorted from smallest to largest."""
    vals = np.linalg.eigvalsh(L)
    vals[np.abs(vals) < 1e-12] = 0.0
    return vals


def is_connected(edges, n=N):
    """C4. Return True if the graph is connected, False otherwise."""
    if n <= 1:
        return True
    lam = eigenvalues(laplacian(edges, n=n))
    return bool(lam[1] > 1e-9)


def disconnecting_failures(edges, n=N):
    """C5. Return the list of drones whose failure leaves the remaining drones disconnected.
    A failed drone takes all of its links with it."""
    failing = []
    for failed in range(n):
        remaining = [idx for idx in range(n) if idx != failed]
        remap = {old: new for new, old in enumerate(remaining)}
        sub_edges = [
            (remap[i], remap[j])
            for i, j in edges
            if i != failed and j != failed
        ]
        if not is_connected(sub_edges, n=len(remaining)):
            failing.append(failed + 1)  # 1-indexed drone IDs matching task sheet
    return failing


def main():
    if not GRAPHS:
        print("GRAPHS in common.py is empty. Add the graphs you found in P1, then run again.")
        return
    print(f"{'graph':<12}{'links':>6}  {'eigenvalues of L':<30}{'lambda_2':>9}{'lambda_max':>11}"
          f"  {'connected':<10}{'failures that disconnect it'}")
    for name, edges in GRAPHS.items():
        lam = eigenvalues(laplacian(edges))
        conn = is_connected(edges)
        fails = disconnecting_failures(edges) if conn else "-"
        lam_str = "  ".join(f"{x:5.3f}" for x in np.abs(lam))
        print(f"{name:<12}{len(edges):>6}  {lam_str:<30}{abs(lam[1]):>9.3f}{lam[-1]:>11.3f}"
              f"  {str(conn):<10}{fails if fails else 'none'}")


if __name__ == "__main__":
    main()
