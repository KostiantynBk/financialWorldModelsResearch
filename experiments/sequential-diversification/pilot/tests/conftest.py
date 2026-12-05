import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

# Fabricated law for tests ONLY (deliberately different from the true law).
FAB_LAW = dict(p_initial_A=0.5, p_switch=0.3, p_cushion_equals_identity=0.65,
               p_core_plus=0.5, magnitude=0.07)


@pytest.fixture
def fab_law():
    return dict(FAB_LAW)


def fab_events(n, seed=12345, law=FAB_LAW):
    """Fabricated public events from a fabricated law and a test-only seed."""
    from generate_tapes import generate
    ev, ret = generate(law, n, seed)
    return ev.astype(np.int64), ret
