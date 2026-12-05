"""Frozen constants for Test B. Every value is taken from PROTOCOL.md section B."""
import math

PROTOCOL_SHA256 = "6423e48c7d53a6dad62071a712f85457564f841cbc560a87bcbcbf10b555112c"

N_STOCKS = 5
N_SESSIONS = 72            # t = 0..71
PREV_CLOSE = 100.0         # C[-1]
FIRST_DECISION_T = 8       # first fill at open t=8, decided at close 7
LAST_DECISION_T = 71
N_DECISIONS = LAST_DECISION_T - FIRST_DECISION_T + 1   # 64
INITIAL_CASH = 10_000.0
FEE_RATE = 0.001

# disturbance law
GAP_HALF_WIDTH = 0.0015
Z_HALF_WIDTH = math.sqrt(3.0)
KEEP_PROB = 0.80
B_CONST = 0.0004
B_GAP_SIGN = 0.0012
B_HIDDEN = 0.0035
B_COMMON = 0.002
B_IDIO = 0.004

# seeds and sizes
FIT_SEED, FIT_E, FIT_E_PERSISTENT = 47201, 192, 96      # first 96 P, remaining F
CAL_SEED, CAL_E, CAL_E_PERSISTENT = 47202, 128, 64      # first 64 P, remaining 64 F
EVAL_SEED, EVAL_GROUPS = 47203, 256                     # both forks per group
BOOT_SEED, BOOT_DRAWS = 47204, 5000
OFFICIAL_SEEDS = (FIT_SEED, CAL_SEED, EVAL_SEED, BOOT_SEED)

# base forecast (pooled ridge)
RIDGE_PENALTY = 20.0
FIT_T_FIRST = 3            # decisions t=3..71 in fit
CAL_T_FIRST = 4            # calibration t=4..71
N_FEATURES = 4
FEATURE_NAMES = ("sign_gap_prev", "b_prev", "mean_b_prev3", "xs_mean_b_prev")

# allocator
QUAD_PENALTY = 0.012       # objective uses (QUAD_PENALTY/2) * sum w^2
ALLOC_FEE_PENALTY = 0.001
HOLD_TOL = 1e-12
CHANGED_TARGET_TOL = 1e-8

ARMS = ("OFF", "ON", "CAL")
EXTERNAL = ("CASH", "EW")
ALL_ACCOUNTS = ARMS + EXTERNAL
BRANCHES = ("P", "F")

# gates
GATE_DOLLARS = 25.0
GATE_DD_PP = 1.0
