"""Deterministic serialization and hashing (npy without pickle; canonical JSON)."""
import hashlib
import json
import os

import numpy as np


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: str) -> str:
    with open(path, "rb") as fh:
        return sha256_bytes(fh.read())


def array_digest(a: np.ndarray) -> str:
    """Content hash independent of the .npy header: dtype|shape|C-order bytes."""
    a = np.ascontiguousarray(a)
    head = f"{a.dtype.str}|{a.shape}|".encode()
    return sha256_bytes(head + a.tobytes())


def to_jsonable(x):
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return to_jsonable(x.tolist())
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    return x


def canonical_json(obj) -> str:
    return json.dumps(to_jsonable(obj), sort_keys=True, indent=1, ensure_ascii=True,
                      allow_nan=False) + "\n"


def write_json(path: str, obj, exclusive: bool = False) -> str:
    text = canonical_json(obj).encode("ascii")
    mode = "xb" if exclusive else "wb"
    with open(path, mode) as fh:
        fh.write(text)
    return sha256_bytes(text)


def save_arrays(directory: str, arrays: dict) -> dict:
    """Save each array as <name>.npy; return manifest {name: {file_sha256, content_sha256,...}}."""
    os.makedirs(directory, exist_ok=True)
    manifest = {}
    for name in sorted(arrays):
        a = np.ascontiguousarray(arrays[name])
        path = os.path.join(directory, f"{name}.npy")
        with open(path, "xb") as fh:
            np.save(fh, a, allow_pickle=False)
        manifest[name] = {"file": f"{name}.npy", "file_sha256": sha256_file(path),
                          "content_sha256": array_digest(a), "dtype": a.dtype.str,
                          "shape": list(a.shape)}
    return manifest


def load_array(directory: str, name: str) -> np.ndarray:
    return np.load(os.path.join(directory, f"{name}.npy"), allow_pickle=False)
