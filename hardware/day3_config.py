"""COLD'26 Day 3 - every setting you may want to change, in one place.
Used by the simulation (day3_mission.py) and by the hardware script (day3_hardware.py)."""

# ---- mission --------------------------------------------------------------
GRAPH = "ring"                 # communication graph (a name from GRAPHS in common.py)
A = (0.0, 0.0)               # where the square is assembled [m]
B = (1.0, 1.0)                 # where it is carried to [m]
T_ASSEMBLE = 3.0              # the leader waits at A this long while the square assembles [s]
T_MOVE = 5.0                  # duration of the carry from A to B [s]
T_HOLD = 3.0                   # the square holds at B this long at the end [s]
SEES_LEADER = [1, 1, 1, 1]     # drones 1-4: 1 if that drone sees the leader

# ---- gains ------------------------------------------------------------------
K = 1.0                        # formation gain
K0 = 1.0                       # leader gain
VMAX = 2.0                     # speed cap for every drone [m/s]

# ---- simulation -------------------------------------------------------------
DT = 0.01                      # simulation step [s]
START = "near_corners"         # "near_corners": each drone set down near its own corner of the square at A
                               # "random":       random_start(SEED) from common.py (Day 1)
SEED = 1                       # seed of the start
NEAR = 0.25                    # near_corners: each drone within this distance of its corner [m]

# ---- requirements the mission must meet -----------------------------------------
REQ_D_MIN = 0.25               # closest approach between any two drones [m]
REQ_MAX_LAG = 0.30             # largest distance between the square's centre and the leader during the carry [m]
REQ_FINAL_SHAPE = 0.01         # cable error at the end [m]
REQ_FINAL_POSITION = 0.05      # distance from the square's centre to B at the end [m]

# ---- circle (hardware only: day3_hardware.py --mode circle) ------------------------
CIRCLE_CENTRE = (0.0, 0.0)     # centre of the leader's circle [m]
CIRCLE_RADIUS = 0.8            # radius of the leader's circle [m]; corners reach radius + 0.71 m
T_CIRCLE = 30.0                # time for the laps, with a smooth start and stop [s]
LAPS = 1                       # number of laps

# ---- hardware (day3_hardware.py) --------------------------------------------------
URIS = [                       # one radio address per drone, drone 1 first: set these to your drones
    "radio://0/80/2M/E7E7E7E735",
    "radio://0/80/2M/E7E7E7E734",
    "radio://0/80/2M/E7E7E7E733",
    "radio://0/80/2M/E7E7E7E738",
]
HEIGHT = 0.5                   # flight height [m]
GEOFENCE = 1.8
START_TOLERANCE = 0.4          # before take-off, each drone must be within this distance of its own corner [m]
MIN_START_SEP = 0.5            # ... and every two drones at least this far apart [m]
