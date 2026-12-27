"""
Meridian Logistics — The Formaliser's Gauntlet
Instance: FG-C5D618C53A

A mixed-integer linear programming (MILP) model solved with SciPy's
HiGHS MILP solver. Install with: python -m pip install scipy

Run: python meridian_FG-C5D618C53A_model.py

The prose brief governs over the stale data export. In particular, J4 is
eligible for M3 and M5 because Section G waives Section F's M5 restriction.
"""

from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix
import numpy as np

INSTANCE = "FG-C5D618C53A"
JOBS = [f"J{i}" for i in range(1, 19)]
LINES = [f"M{i}" for i in range(1, 7)]
LINE_TIER = {line: i for i, line in enumerate(LINES, start=1)}

COST = {
    "J1":  {"M1": 9, "M2": 11, "M3": 11, "M4": 7, "M5": 9, "M6": 1},
    "J2":  {"M1": 10, "M2": 1, "M3": 8, "M4": 9, "M5": 7, "M6": 8},
    "J3":  {"M1": 7, "M2": 8, "M3": 3, "M4": 13, "M5": 13, "M6": 10},
    "J4":  {"M1": 7, "M2": 10, "M3": 12, "M4": 9, "M5": 1, "M6": 11},
    "J5":  {"M1": 3, "M2": 7, "M3": 7, "M4": 11, "M5": 10, "M6": 11},
    "J6":  {"M1": 10, "M2": 13, "M3": 8, "M4": 1, "M5": 13, "M6": 10},
    "J7":  {"M1": 8, "M2": 3, "M3": 9, "M4": 9, "M5": 13, "M6": 8},
    "J8":  {"M1": 12, "M2": 7, "M3": 10, "M4": 13, "M5": 1, "M6": 7},
    "J9":  {"M1": 13, "M2": 11, "M3": 9, "M4": 9, "M5": 1, "M6": 8},
    "J10": {"M1": 2, "M2": 11, "M3": 10, "M4": 10, "M5": 1, "M6": 10},
    "J11": {"M1": 13, "M2": 11, "M3": 9, "M4": 7, "M5": 1, "M6": 10},
    "J12": {"M1": 8, "M2": 10, "M3": 8, "M4": 2, "M5": 13, "M6": 10},
    "J13": {"M1": 7, "M2": 7, "M3": 3, "M4": 11, "M5": 13, "M6": 9},
    "J14": {"M1": 2, "M2": 13, "M3": 9, "M4": 13, "M5": 7, "M6": 9},
    "J15": {"M1": 8, "M2": 8, "M3": 3, "M4": 7, "M5": 9, "M6": 13},
    "J16": {"M1": 12, "M2": 1, "M3": 9, "M4": 9, "M5": 9, "M6": 13},
    "J17": {"M1": 8, "M2": 8, "M3": 8, "M4": 10, "M5": 11, "M6": 1},
    "J18": {"M1": 12, "M2": 8, "M3": 11, "M4": 2, "M5": 10, "M6": 7},
}

# Corrected from the prose brief. Section G explicitly restores J4's M5 clearance.
ELIGIBLE = {
    "J1": ["M1", "M2", "M4", "M6"],
    "J2": ["M1", "M2", "M3", "M4"],
    "J3": ["M3", "M4"],
    "J4": ["M3", "M5"],
    "J5": ["M1", "M2", "M4", "M5"],
    "J6": ["M2", "M3", "M4", "M6"],
    "J7": ["M1", "M2", "M3", "M6"],
    "J8": ["M1", "M2", "M3", "M5"],
    "J9": ["M1", "M3", "M5", "M6"],
    "J10": ["M1", "M5"],
    "J11": ["M3", "M4", "M5", "M6"],
    "J12": ["M4", "M5"],
    "J13": ["M1", "M2", "M3", "M5"],
    "J14": ["M1", "M3"],
    "J15": ["M2", "M3", "M4", "M5"],
    "J16": ["M1", "M2"],
    "J17": ["M1", "M6"],
    "J18": ["M1", "M4", "M5", "M6"],
}

SEPARATIONS = [
    ("J17", "J4"), ("J17", "J6"), ("J14", "J18"),
    ("J17", "J8"), ("J13", "J16"),
]
PRECEDENCE = [
    ("J15", "J8"), ("J7", "J15"),
    ("J13", "J9"), ("J10", "J16"),
]
CAPACITY = 4
M1_EXACT_COUNT = 3
OBJECTIVE_TARGET = 32

# Binary decision variable x[j, m] = 1 iff job j is assigned to line m.
pairs = [(j, m) for j in JOBS for m in LINES]
index = {pair: k for k, pair in enumerate(pairs)}
n = len(pairs)

objective = np.array([COST[j][m] for j, m in pairs], dtype=float)
integrality = np.ones(n, dtype=int)
lower_bounds = np.zeros(n)
upper_bounds = np.array(
    [1.0 if m in ELIGIBLE[j] else 0.0 for j, m in pairs]
)

rows, lows, highs = [], [], []

# Every job is assigned to exactly one line.
for j in JOBS:
    row = np.zeros(n)
    for m in LINES:
        row[index[(j, m)]] = 1
    rows.append(row); lows.append(1); highs.append(1)

# Each line can handle at most four jobs.
for m in LINES:
    row = np.zeros(n)
    for j in JOBS:
        row[index[(j, m)]] = 1
    rows.append(row); lows.append(0); highs.append(CAPACITY)

# M1 must run exactly three jobs.
row = np.zeros(n)
for j in JOBS:
    row[index[(j, "M1")]] = 1
rows.append(row); lows.append(M1_EXACT_COUNT); highs.append(M1_EXACT_COUNT)

# Separated job pairs cannot share a line.
for j1, j2 in SEPARATIONS:
    for m in LINES:
        row = np.zeros(n)
        row[index[(j1, m)]] = 1
        row[index[(j2, m)]] = 1
        rows.append(row); lows.append(0); highs.append(1)

# First job must be on a strictly higher-priority (lower-numbered) line.
for higher_job, lower_job in PRECEDENCE:
    row = np.zeros(n)
    for m in LINES:
        tier = LINE_TIER[m]
        row[index[(higher_job, m)]] += tier
        row[index[(lower_job, m)]] -= tier
    rows.append(row); lows.append(-np.inf); highs.append(-1)

A = np.vstack(rows)
constraints = LinearConstraint(A, np.array(lows), np.array(highs))

result = milp(
    c=objective,
    integrality=integrality,
    bounds=Bounds(lower_bounds, upper_bounds),
    constraints=constraints,
    options={"disp": False},
)

if not result.success:
    raise RuntimeError(f"HiGHS did not find an optimal solution: {result.message}")

assignment = {}
for j in JOBS:
    chosen = [m for m in LINES if result.x[index[(j, m)]] > 0.5]
    assert len(chosen) == 1, (j, chosen)
    assignment[j] = chosen[0]

total_cost = sum(COST[j][assignment[j]] for j in JOBS)

# Independent checks of the returned certificate.
assert all(assignment[j] in ELIGIBLE[j] for j in JOBS)
assert all(sum(assignment[j] == m for j in JOBS) <= CAPACITY for m in LINES)
assert sum(assignment[j] == "M1" for j in JOBS) == M1_EXACT_COUNT
assert all(assignment[a] != assignment[b] for a, b in SEPARATIONS)
assert all(LINE_TIER[assignment[a]] < LINE_TIER[assignment[b]]
           for a, b in PRECEDENCE)
assert total_cost <= OBJECTIVE_TARGET

print("Instance:", INSTANCE)
print("Solver: SciPy milp (HiGHS)")
print("Assignment:", assignment)
print("Line counts:", {m: sum(assignment[j] == m for j in JOBS) for m in LINES})
print("Objective:", total_cost)
print("All constraint checks passed.")
