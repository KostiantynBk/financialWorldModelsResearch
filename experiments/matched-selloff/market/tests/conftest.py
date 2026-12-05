import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

# Invented, non-official fixture seeds only (never 19017 / 29017 / 39017 / 49017).
FIXTURE_SEEDS = (11, 12, 13)
