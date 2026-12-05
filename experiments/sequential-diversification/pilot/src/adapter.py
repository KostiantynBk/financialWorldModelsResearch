"""Thin FROZEN-INFERENCE-ONLY adapter for external scoring harnesses.

No training, no law, no probabilities, no hidden state, no future events: the caller passes
only the public prefix and the policy's own actual book; the adapter returns action codes.

Encoding (identical to src/policies.py):
  event   e = 2*[cushion == B] + [core sign == +1]
          0 = (core -, cushion A)  1 = (core +, cushion A)  2 = (core -, cushion B)  3 = (core +, cushion B)
          cushion A means basket A moves opposite to the core that period.
  d       decision 1, 2, 3 (before periods 5, 6, 7); prefix holds exactly 3+d events.
  book    (core, A, B) dollar values at the boundary, after the previous period's returns and
          before trading; start (1, 0.5, 0.5).
  action  0 = HOLD (no trade, drift kept, no fee)
          1 = target A share 0   (all satellite in B, after fees)
          2 = target A share 1/4
          3 = target A share 1/2
          4 = target A share 3/4
          5 = target A share 1   (all satellite in A, after fees)
          A target equal to the current A share is masked (duplicate HOLD) and never returned.
"""
from pathlib import Path
import numpy as np

from .common import N_PERIODS
from .policies import load_policy

ACTION_NAMES = {0: "HOLD", 1: "target_A_0", 2: "target_A_1/4", 3: "target_A_1/2",
                4: "target_A_3/4", 5: "target_A_1"}


class FrozenAdapter:
    def __init__(self, capsule_dir, cache=True):
        self.path = Path(capsule_dir)
        self.policy = load_policy(self.path)   # verifies file SHA-256 and content digest
        self.name = self.path.name
        self._cache = {} if cache else None

    @staticmethod
    def _pad(prefixes, d):
        p = np.asarray(prefixes, dtype=np.int64)
        if p.ndim == 1:
            p = p[None, :]
        if p.shape[1] == 3 + d:
            out = np.full((len(p), N_PERIODS), -1, dtype=np.int64)
            out[:, :3 + d] = p
            return out
        if p.shape[1] == N_PERIODS:
            return p
        raise ValueError("prefixes must be (n, 3+d) or (n, 7) with -1 padding")

    def actions(self, prefixes, books, d):
        """prefixes (n,3+d) or (n,7); books (n,3); d in {1,2,3}. Returns int64 (n,)."""
        d = int(d)
        P = self._pad(prefixes, d)
        B = np.asarray(books, dtype=float).reshape(-1, 3)
        if len(P) != len(B):
            raise ValueError("prefixes and books differ in length")
        if self._cache is None:
            return self.policy.choose_batch(P, B, d)
        keys = [(d, P[i].tobytes(), B[i].tobytes()) for i in range(len(P))]
        miss = [i for i, k in enumerate(keys) if k not in self._cache]
        if miss:
            got = self.policy.choose_batch(P[miss], B[miss], d)
            for i, a in zip(miss, got):
                self._cache[keys[i]] = int(a)
        return np.array([self._cache[k] for k in keys], dtype=np.int64)

    def action(self, events, book, d):
        return int(self.actions([list(events)], [book], d)[0])


def load_all(capsules_root):
    """All policy capsules (skips WM_* and BLIND models)."""
    out = {}
    for p in sorted(Path(capsules_root).iterdir()):
        if p.name.startswith("WM_") or p.name == "BLIND":
            continue
        out[p.name] = FrozenAdapter(p)
    return out
