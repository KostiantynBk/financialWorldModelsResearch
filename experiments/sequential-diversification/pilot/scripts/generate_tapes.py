"""Public-tape generator. One of only two programs that read law/law.json.
Refuses to run without PREFLIGHT_CLEARED.txt and never overwrites existing tapes.
Hidden identities are drawn in memory and discarded; only public events/returns are written."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import ROOT_TRAIN, ROOT_VAL, N_TRAIN, N_VAL, N_PERIODS  # noqa: E402
from src.ledger import event_returns_arr  # noqa: E402
from src.policies import sha256_file  # noqa: E402

LAW = ROOT / "law" / "law.json"


def generate(law, n, entropy):
    """PROTOCOL §1.1. Uniform block u (n,7,3): [:, t, 0] h_1 (t=0) / switch (t>=1),
    [:, t, 1] cushion-equals-identity, [:, t, 2] core sign."""
    rng = np.random.default_rng(np.random.SeedSequence(entropy))
    u = rng.random((n, N_PERIODS, 3))
    h = np.zeros((n, N_PERIODS), dtype=np.int64)  # 0 = A, 1 = B
    h[:, 0] = (u[:, 0, 0] >= law["p_initial_A"]).astype(np.int64)
    for t in range(1, N_PERIODS):
        sw = u[:, t, 0] < law["p_switch"]
        h[:, t] = np.where(sw, 1 - h[:, t - 1], h[:, t - 1])
    c = np.where(u[:, :, 1] < law["p_cushion_equals_identity"], h, 1 - h)
    plus = (u[:, :, 2] < law["p_core_plus"]).astype(np.int64)
    events = (2 * c + plus).astype(np.int8)
    returns = event_returns_arr(events.astype(np.int64), law["magnitude"])
    del h  # hidden identity never leaves this function
    return events, returns


def summary(events):
    ev = events.astype(np.int64)
    cush = (ev >> 1) & 1
    return dict(n=int(len(ev)), unique_full_tapes=int(len({tuple(r) for r in ev})),
                unique_cushion_patterns=int(len({tuple(r) for r in cush})),
                unique_warmup_prefixes=int(len({tuple(r[:4]) for r in ev})),
                event_counts=np.bincount(ev.ravel(), minlength=4).tolist(),
                cushion_A_fraction=float((cush == 0).mean()), plus_fraction=float((ev & 1).mean()))


def main():
    if not (ROOT / "PREFLIGHT_CLEARED.txt").exists():
        sys.exit("Preflight not cleared: refusing to generate tapes.")
    out = ROOT / "tapes"
    if out.exists() and any(out.iterdir()):
        sys.exit("tapes/ already populated: refusing to overwrite (one data draw only).")
    out.mkdir(exist_ok=True)
    law = json.loads(LAW.read_text())
    meta = dict(protocol_sha256=sha256_file(ROOT / "PROTOCOL.md"),
                train_entropy=ROOT_TRAIN, val_entropy=ROOT_VAL)
    for name, n, ent in (("train", N_TRAIN, ROOT_TRAIN), ("val", N_VAL, ROOT_VAL)):
        ev, ret = generate(law, n, ent)
        np.savez(out / f"{name}.npz", events=ev, returns=ret)
        meta[name] = summary(ev)
        meta[name]["sha256"] = sha256_file(out / f"{name}.npz")
    tr = {tuple(r) for r in np.load(out / "train.npz")["events"]}
    va = {tuple(r) for r in np.load(out / "val.npz")["events"]}
    meta["train_val_shared_full_tapes"] = len(tr & va)
    (out / "tapes_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
