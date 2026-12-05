"""Write MANIFEST.json (SHA-256 of code, protocol, tapes, capsules, tables, logs) or compare
array content digests against an identical-seed replay directory."""
import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.policies import sha256_file, content_digest, load_policy, POLICY_TYPES  # noqa: E402
from src.tables import build_table  # noqa: E402

TRACKED = ("PROTOCOL.md", "PRE_FIT_ADDENDUM.md", "README.md", "src", "scripts", "tests", "law", "tapes", "capsules", "tables", "logs")


def files(root):
    for name in TRACKED:
        p = root / name
        if p.is_file():
            yield p
        elif p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and "__pycache__" not in f.parts and ".pytest_cache" not in f.parts:
                    yield f


def npz_digests(d):
    out = {}
    for f in sorted(Path(d).rglob("*.npz")):
        with np.load(f, allow_pickle=False) as z:
            out[str(f.relative_to(d)).replace("\\", "/")] = content_digest({k: z[k] for k in z.files})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", default=None, help="replay root to compare content digests")
    ap.add_argument("--inference-replay", action="store_true",
                    help="rebuild every table in memory from frozen capsules and compare content digests")
    args = ap.parse_args()
    if args.inference_replay:
        stored = npz_digests(ROOT / "tables")
        res = {}
        for cap in sorted((ROOT / "capsules").iterdir()):
            cfg = json.loads((cap / "config.json").read_text())
            if cfg["type"] not in POLICY_TYPES:
                continue
            tab = build_table(load_policy(cap).choose_batch, cfg["magnitude"])
            res[cap.name] = dict(replayed=content_digest(tab), stored=stored.get(f"{cap.name}.npz"))
            res[cap.name]["identical"] = res[cap.name]["replayed"] == res[cap.name]["stored"]
        out = dict(all_identical=all(v["identical"] for v in res.values()), n=len(res), tables=res,
                   note="array-content digests; .npz container bytes embed zip timestamps")
        (ROOT / "inference_replay.json").write_text(json.dumps(out, indent=2))
        print("inference replay identical:", out["all_identical"], "n =", out["n"])
        return
    if args.compare:
        rep = Path(args.compare)
        res = {}
        for sub in ("capsules", "tables"):
            a, b = npz_digests(ROOT / sub), npz_digests(rep / sub)
            res[sub] = dict(n=len(a), identical=sorted(k for k in a if b.get(k) == a[k]),
                            different=sorted(k for k in a if k in b and b[k] != a[k]),
                            missing=sorted(set(a) ^ set(b)))
        (ROOT / "replay_check.json").write_text(json.dumps(res, indent=2))
        print(json.dumps({k: dict(n=v["n"], n_identical=len(v["identical"]), different=v["different"],
                                  missing=v["missing"]) for k, v in res.items()}, indent=2))
        return
    if (ROOT / "MANIFEST.json").exists():
        sys.exit("MANIFEST.json exists: already frozen.")
    fh = {str(f.relative_to(ROOT)).replace("\\", "/"): sha256_file(f) for f in files(ROOT)}
    comb = hashlib.sha256("".join(f"{k}:{v}\n" for k, v in sorted(fh.items())).encode()).hexdigest()
    man = dict(frozen=True, created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
               files=fh, capsule_content_digests=npz_digests(ROOT / "capsules"),
               table_content_digests=npz_digests(ROOT / "tables"), combined_sha256=comb)
    (ROOT / "MANIFEST.json").write_text(json.dumps(man, indent=2))
    print("combined_sha256", comb, "files", len(fh))


if __name__ == "__main__":
    main()
