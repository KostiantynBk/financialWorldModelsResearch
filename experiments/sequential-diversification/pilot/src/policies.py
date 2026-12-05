"""Safe inference interface for frozen capsules (json + npz, allow_pickle=False).

Encoding
  event code  e = 2*[cushion == B] + [core sign == +1]   (0=(-,A) 1=(+,A) 2=(-,B) 3=(+,B))
  book        (core, A, B) dollar values at the decision boundary (after the previous
              period's returns, before trading). Start (1, 0.5, 0.5).
  decision d  1..3 ; at decision d the public prefix has exactly 3+d events (periods 1..3+d).
  action      0 = HOLD; 1..5 = target A fraction 0, 1/4, 1/2, 3/4, 1 of the satellite after fees.
  prefix arr  (n,7) int, -1 for unobserved periods (choose_batch rejects any future slot).
"""
import hashlib
import json
from pathlib import Path
import numpy as np

from .common import MLP, ACTOR_SIZES, CRITIC_SIZES, D_SIZES, WM_SIZES, features, N_PERIODS
from .ledger import feasible_mask_batch, select_batch, select, feasible_mask
from .models import HMMBelief, plan_q, c1_values, choose_h, choose_f

POLICY_TYPES = ("actor", "D", "C2", "H", "F", "C1")


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def content_digest(arrays):
    h = hashlib.sha256()
    for k in sorted(arrays):
        a = np.ascontiguousarray(arrays[k])
        h.update(k.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def save_capsule(path, config, arrays=None):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    cfg = dict(config)
    if arrays:
        np.savez(path / "weights.npz", **arrays)
        cfg["weights_sha256"] = sha256_file(path / "weights.npz")
        cfg["content_digest"] = content_digest(arrays)
    (path / "config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True))
    return cfg


def _load_arrays(path, cfg):
    f = Path(path) / "weights.npz"
    if sha256_file(f) != cfg["weights_sha256"]:
        raise ValueError(f"weights hash mismatch in {path}")
    with np.load(f, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    if content_digest(arrays) != cfg["content_digest"]:
        raise ValueError(f"content digest mismatch in {path}")
    return arrays


def check_prefix(prefix, d):
    prefix = np.asarray(prefix, dtype=np.int64)
    if prefix.ndim != 2 or prefix.shape[1] != N_PERIODS:
        raise ValueError("prefix must be (n,7)")
    n_obs = 3 + d
    if (prefix[:, :n_obs] < 0).any() or (prefix[:, :n_obs] > 3).any():
        raise ValueError("observed slots must be event codes 0..3")
    if (prefix[:, n_obs:] != -1).any():
        raise ValueError("future slots must be -1 (no look-ahead)")
    return prefix


class Policy:
    def __init__(self, cfg, arrays=None):
        self.cfg, self.type = cfg, cfg["type"]
        if self.type not in POLICY_TYPES:
            raise ValueError(f"not a policy capsule: {self.type}")
        self.m = cfg.get("magnitude")
        if self.type == "actor":
            self.actor = MLP.from_npz(arrays, ACTOR_SIZES, "actor_")
        elif self.type == "D":
            self.q = {d: MLP.from_npz(arrays, D_SIZES, f"d{d}_") for d in (1, 2, 3)}
        elif self.type == "C2":
            self.model = HMMBelief(cfg["q"], cfg["eps"], cfg["p_plus"])

    def scores(self, prefix, books, d):
        """Values/logits per action (n,6) used for greedy choice (actor, D only)."""
        X = features(prefix, books, d)
        if self.type == "actor":
            return self.actor(X)
        out = self.q[d](X)                       # (n,12): col = c*6 + a, c in (HOLD, C1)
        return np.maximum(out[:, :6], out[:, 6:])  # max of predicted expectations per action

    def choose_batch(self, prefix, books, d):
        d = int(d)
        prefix = check_prefix(prefix, d)
        books = np.asarray(books, dtype=float)
        masks = feasible_mask_batch(books)
        if self.type in ("actor", "D"):
            return select_batch(self.scores(prefix, books, d), books, masks)
        out = []
        for p, b in zip(prefix, books):
            ev = [int(x) for x in p[:3 + d]]
            out.append(self.choose(ev, b, d))
        return np.array(out, dtype=np.int64)

    def choose(self, events, book, d):
        d = int(d)
        if len(events) != 3 + d:
            raise ValueError("decision d requires exactly 3+d public events")
        book = tuple(float(x) for x in book)
        if self.type in ("actor", "D"):
            p = np.full((1, N_PERIODS), -1, dtype=np.int64)
            p[0, :3 + d] = events
            return int(self.choose_batch(p, [book], d)[0])
        if self.type == "H":
            return choose_h(events, book)
        if self.type == "F":
            return choose_f(events, book)
        if self.type == "C1":
            return select(c1_values(events, book, self.m), book, feasible_mask(book))
        if self.type == "C2":
            q = plan_q(self.model, list(events), book, d, self.m)
            return select(q, book, feasible_mask(book))
        raise ValueError(self.type)


def load_policy(path):
    path = Path(path)
    cfg = json.loads((path / "config.json").read_text())
    arrays = _load_arrays(path, cfg) if "weights_sha256" in cfg else None
    return Policy(cfg, arrays)


def load_wm(path):
    path = Path(path)
    cfg = json.loads((path / "config.json").read_text())
    if cfg["type"] != "wm":
        raise ValueError("not a world-model capsule")
    return MLP.from_npz(_load_arrays(path, cfg), WM_SIZES, "wm_"), cfg
