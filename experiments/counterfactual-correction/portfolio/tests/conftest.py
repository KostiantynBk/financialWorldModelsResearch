import numpy as np
import pytest

from tb import config as K
from tb.generate import draw_primitives, build_market

# Fixture seeds are deliberately unrelated to the official 47201-47204 seeds.
FIXTURE_SEEDS = (11, 12, 13, 14, 101, 102, 103, 104, 777)
assert not set(FIXTURE_SEEDS) & set(K.OFFICIAL_SEEDS)


@pytest.fixture
def tiny_market():
    prims = draw_primitives(11, 3)
    pers = np.array([True, False, True])
    return prims, pers, build_market(prims, pers)
