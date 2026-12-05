import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # matched-selloff/
for sub in ("market/src", "learner/src", "learner/tests", "verify"):
    p = os.path.join(HERE, sub)
    if p not in sys.path:
        sys.path.insert(0, p)
