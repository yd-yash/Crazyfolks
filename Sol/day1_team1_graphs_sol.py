"""COLD'26 Day 1 - Team 1: Graphs and the Laplacian.

Write the four functions marked TODO, add your graphs to GRAPHS in
common.py, then run:   python day1_team1_graphs.py

SOLVED VERSION.  Conventions used everywhere in this file:
  * A graph is an EDGE LIST, e.g. [(0, 1), (1, 2)].  Drone n on the task sheet is index n-1.
  * Links are undirected: the edge (i, j) means i sees j AND j sees i.
"""
import numpy as np
from common import N, GRAPHS


def adjacency_matrix(edges, n=N):
    """C1. Return the adjacency matrix A of the graph given by the edge list.

    A[i, j] = 1 if drones i and j are neighbours, else 0.  Because links are
    undirected we fill BOTH A[i, j] and A[j, i], so A is symmetric.
    """
    A = np.zeros((n, n))              
    for i, j in edges:
        A[i, j] = 1.0
        A[j, i] = 1.0                 
    return A


def laplacian(edges, n=N):
    """C2. Return the graph Laplacian L = D - A.

    D is diagonal and D[i, i] = degree of drone i = number of neighbours
    = sum of row i of A.  Every row of L then sums to zero (degree - degree).
    """
    A = adjacency_matrix(edges, n)
    D = np.diag(A.sum(axis=1))      
    return D - A


def eigenvalues(L):
    """C3. Return the eigenvalues of L, sorted from smallest to largest.

    L is symmetric, so np.linalg.eigvalsh (the routine for symmetric matrices)
    is the right tool: it returns REAL eigenvalues already sorted ascending.
    (The same function is reused on Day 2 for the symmetric matrix k L + k0 B.)
    """
    return np.linalg.eigvalsh(L)


def _connected_on(edges, nodes):
    """Helper: is the graph restricted to the drones in `nodes` connected?
    Edges that touch a drone outside `nodes` are ignored.
    Method: breadth-first search from one drone; connected <=> it reaches all of them."""
    nodes = list(nodes)
    if len(nodes) <= 1:
        return True    
    allowed = set(nodes)
    nbrs = {v: [] for v in nodes}
    for i, j in edges:
        if i in allowed and j in allowed:
            nbrs[i].append(j)
            nbrs[j].append(i)
    seen = {nodes[0]}
    queue = [nodes[0]]
    while queue:
        v = queue.pop(0)
        for w in nbrs[v]:
            if w not in seen:
                seen.add(w)
                queue.append(w)
    return len(seen) == len(nodes)


def is_connected(edges, n=N):
    """C4. Return True if the graph is connected, False otherwise.

    Two independent ways exist: (a) breadth-first search (used here, exact, no
    rounding) and (b) "lambda_2 > 0" from the eigenvalues.  We use (a) and
    cross-check against (b) in main() so the table also verifies the theory.
    """
    return _connected_on(edges, range(n))


def disconnecting_failures(edges, n=N):
    """C5. Return the list of drones whose failure leaves the remaining drones disconnected.
    A failed drone takes all of its links with it.

    For every drone f: delete f (and with it all its links) and test whether the
    other n-1 drones are still connected.  Returned numbers are INDICES (0-3);
    add 1 to get the drone labels used on the task sheet.
    """
    bad = []
    for f in range(n):
        remaining = [v for v in range(n) if v != f]
        if not _connected_on(edges, remaining):
            bad.append(f)
    return bad


def main():
    if not GRAPHS:
        print("GRAPHS in common.py is empty. Add the graphs you found in P1, then run again.")
        return
    print(f"{'graph':<12}{'links':>6}  {'eigenvalues of L':<30}{'lambda_2':>9}{'lambda_max':>11}"
          f"  {'connected':<10}{'failures that disconnect it'}")
    for name, edges in GRAPHS.items():
        lam = eigenvalues(laplacian(edges))
        conn = is_connected(edges)

        assert conn == (lam[1] > 1e-9), f"theory check failed for {name}"
        fails = disconnecting_failures(edges) if conn else "-"
        lam_str = "  ".join(f"{x:5.3f}" for x in np.abs(lam))
        shown = [f + 1 for f in fails] if isinstance(fails, list) else fails
        print(f"{name:<12}{len(edges):>6}  {lam_str:<30}{abs(lam[1]):>9.3f}{lam[-1]:>11.3f}"
              f"  {str(conn):<10}{shown if shown else 'none'}")


if __name__ == "__main__":
    main()