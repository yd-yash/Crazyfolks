"""COLD'26 Flying in Formation - shared definitions for Day 1.

Used by both teams. Everything here is given, except GRAPHS.
"""
import itertools
import numpy as np

N = 4  # number of drones

# Drones are numbered 1-4 on the task sheet, anticlockwise from the bottom-left corner. In code they are indices 0-3 (drone i on the sheet = index i-1).
# Slot offsets h_i of a 1 m square, measured from its centre (metres).
H = np.array([[-0.5, -0.5],
              [ 0.5, -0.5],
              [ 0.5,  0.5],
              [-0.5,  0.5]])

# Communication graphs as edge lists, e.g. "name": [(0, 1), (1, 2)].
# Team 1 (task C5): add every connected graph you found in P1.
GRAPHS = {
    "line":     [(0, 1), (1, 2), (2, 3)],
    "star":     [(0, 1), (0, 2), (0, 3)],
    "paw":      [(0, 1), (1, 2), (2, 3), (1, 3)],
    "ring":     [(0, 1), (1, 2), (2, 3), (3, 0)],
    "diamond":  [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)],
    "complete": list(itertools.combinations(range(N), 2)),
}


def neighbours(edges, n=N):
    """Neighbour list of every drone, from an undirected edge list."""
    nbrs = [[] for _ in range(n)]
    for i, j in edges:
        nbrs[i].append(j)
        nbrs[j].append(i)
    return nbrs


def random_start(seed=1, spread=1.5):
    """Random start positions, uniform in [-spread, spread] in x and y.
    The same seed always gives the same start."""
    rng = np.random.default_rng(seed)
    return rng.uniform(-spread, spread, size=(N, 2))


def cable_error(p, offsets=H):
    """Largest error among the six inter-drone distances (4 sides of 1 m, 2 diagonals of sqrt(2) m)."""
    err = 0.0
    for i, j in itertools.combinations(range(len(p)), 2):
        d = np.linalg.norm(p[i] - p[j])
        d_star = np.linalg.norm(offsets[i] - offsets[j])
        err = max(err, abs(d - d_star))
    return err


def formation_error(p, offsets=H):
    """Size of the formation error with the common shift removed: ||e - mean(e)||, e_i = p_i - h_i.
    This is the quantity that decays like exp(-k * lambda_2 * t)."""
    e = p - offsets
    return np.linalg.norm(e - e.mean(axis=0))
