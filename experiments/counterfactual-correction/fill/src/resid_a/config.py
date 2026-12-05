"""Frozen constants for Test A. All study values are copied from the frozen protocol (§A).

Portable release: no directory is hard-coded here. Run and protocol locations are explicit
command-line arguments handled by `runtime.py`. The official seeds and sizes below document
the completed study; they are only usable through the explicit `--archival-official-rerun` flag.
"""
from pathlib import Path

# SHA-256 of the private frozen protocol file used by the completed run (and of its lock file).
# The sanitized ../PROTOCOL.md shipped in this release is NOT byte-identical, so its hash differs.
FROZEN_RUN_PROTOCOL_SHA256 = "6423e48c7d53a6dad62071a712f85457564f841cbc560a87bcbcbf10b555112c"
FROZEN_RUN_PROTOCOL_LOCK_SHA256 = "5817c59cc610930f2e92be3c51af3cc957ae093c5f8adc9f3fdb9b36a514e0ab"

PACKAGE_ROOT = Path(__file__).resolve().parents[2]  # .../counterfactual-correction/fill
SRC_DIR = PACKAGE_ROOT / "src"
TEST_DIR = PACKAGE_ROOT / "tests"

# Market design
PRICE_LOW = 50.00
PRICE_HIGH = 50.01
ORDER_QTY = 100
SHARED_PROB = 0.75  # in the shared law, W = U iff H < 0.75

# Study sizes and seeds (PCG64) of the completed official run — archival only
N_TRAIN = 9000
N_EVAL = 2048
SEED_TRAIN = 47101
SEED_EVAL = 47102
SEED_BOOT = 47103
N_BOOT = 5000
OFFICIAL_SEEDS = (SEED_TRAIN, SEED_EVAL, SEED_BOOT)

# Portable fixture mode (default): invented seeds and tiny sizes, unrelated to the study
FIXTURE_SEED_TRAIN = 901
FIXTURE_SEED_EVAL = 902
FIXTURE_SEED_BOOT = 903
FIXTURE_N_TRAIN = 600
FIXTURE_N_EVAL = 64
FIXTURE_N_BOOT = 300

# Gate thresholds (shared law only; strict inequalities on the 90% lower bound)
GATE_SHARES = 1.0
GATE_CASH = 50.0
CI_LOW_PCT = 5.0
CI_HIGH_PCT = 95.0

X_VALUES = (-1, 0, 1)
BID_KEYS = ("low", "high")  # index 0 = $50.00 limit, index 1 = $50.01 limit
TARGET_KEYS = ("qty", "paid")
ARM_KEYS = ("BASE", "HALF", "FULL")
LAW_KEYS = ("shared", "independent")
