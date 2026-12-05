"""Hashing and write-exclusive receipts."""
import hashlib
import json
from pathlib import Path


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_hashes(root: Path, subdirs, suffixes=(".py", ".md", ".ini", ".toml")) -> dict:
    out = {}
    for sd in subdirs:
        for p in sorted((root / sd).rglob("*")):
            if p.is_file() and p.suffix in suffixes and "__pycache__" not in p.parts:
                out[p.relative_to(root).as_posix()] = sha256_file(p)
    return out


def write_exclusive_json(path, obj) -> str:
    """Create a new JSON file; raise FileExistsError if it exists. Returns its sha256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, indent=2, sort_keys=True).encode("utf-8")
    with open(path, "xb") as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
