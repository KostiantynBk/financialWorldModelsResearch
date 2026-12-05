"""Isolated policy-inference host. Run as:  python -I -B host.py <capsule_dir> <forbidden_root>

* Verifies every file listed in <capsule_dir>/manifest.json against its SHA-256 BEFORE import.
* Installs an audit hook BEFORE importing capsule code that blocks: any socket/network event,
  urllib/http/ftp/smtp, subprocess/os.system/exec/spawn/startfile, any write-mode open, and any
  open of a path under <forbidden_root> (the scorer's folder holding evaluation metadata).
* Receives ONLY observation arrays (no branch, group, time index, onset, future) over stdin as
  8-byte little-endian length + .npz bytes (allow_pickle=False); replies the same way.
  Length 0 = shutdown. stdout is reserved for the protocol (policy prints go to stderr).
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import struct
import sys

import numpy as np

OBS_KEYS = ("open_win", "close_win", "shares", "cash", "stock_value_prevclose", "nav_prevclose")
OUT_KEYS = ("keep", "w_cash", "w")


def read_msg(fh):
    hdr = fh.read(8)
    if len(hdr) < 8:
        return None
    (n,) = struct.unpack("<Q", hdr)
    if n == 0:
        return None
    data = fh.read(n)
    if len(data) != n:
        raise EOFError("truncated message")
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def write_msg(fh, arrays):
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    b = buf.getvalue()
    fh.write(struct.pack("<Q", len(b)))
    fh.write(b)
    fh.flush()


def sha_file(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def verify_capsule(capsule_dir):
    mpath = os.path.join(capsule_dir, "manifest.json")
    with open(mpath, "rb") as fh:
        mbytes = fh.read()
    manifest = json.loads(mbytes.decode("utf-8"))
    files = manifest.get("files") or {}
    if not files:
        raise RuntimeError("manifest lists no files")
    for name, sha in files.items():
        p = os.path.normpath(os.path.join(capsule_dir, name))
        if not p.startswith(os.path.normpath(capsule_dir)):
            raise RuntimeError(f"manifest path escapes capsule: {name}")
        if sha_file(p) != sha:
            raise RuntimeError(f"capsule file hash mismatch: {name}")
    entry = manifest.get("entry", "policy.py:load")
    fname, func = entry.split(":")
    if fname not in files:
        raise RuntimeError("entry file not hashed in manifest")
    return manifest, hashlib.sha256(mbytes).hexdigest(), os.path.join(capsule_dir, fname), func


BLOCK_PREFIX = ("socket.", "urllib.", "http.", "ftplib.", "smtplib.", "poplib.", "imaplib.",
                "nntplib.", "telnetlib.", "subprocess.", "os.system", "os.exec", "os.spawn",
                "os.posix_spawn", "os.startfile", "os.fork", "webbrowser.", "winreg.", "_winapi.CreateProcess")


def install_guard(forbidden_root, capsule_dir=None, hashed_files=()):
    froot = os.path.normcase(os.path.abspath(forbidden_root))
    croot = os.path.normcase(os.path.abspath(capsule_dir)) if capsule_dir else None
    # hashed files + manifest.json itself (its SHA is pinned by the release and reported by the host)
    allowed = {os.path.normcase(os.path.normpath(os.path.join(capsule_dir, f)))
               for f in list(hashed_files) + ["manifest.json"]} if capsule_dir else set()

    def hook(event, args):
        if event.startswith(BLOCK_PREFIX):
            raise PermissionError(f"blocked in policy host: {event}")
        if event == "open":   # raised by io.open (mode str) and os.open (mode None, flags int)
            path, mode = args[0], args[1]
            flags = args[2] if len(args) > 2 else 0
            if isinstance(mode, str) and any(ch in mode for ch in "wax+"):
                raise PermissionError(f"write blocked in policy host: {path}")
            if isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND):
                raise PermissionError(f"low-level write blocked in policy host: {path}")
            if isinstance(path, (str, bytes, os.PathLike)):
                p = os.path.normcase(os.path.abspath(os.fsdecode(path)))
                if p.startswith(froot):
                    raise PermissionError(f"read of scorer folder blocked: {path}")
                if croot and p.startswith(croot + os.sep) and p not in allowed:
                    # only files hashed in the manifest may be read/imported from the capsule
                    raise PermissionError(f"unhashed capsule file blocked: {path}")

    sys.addaudithook(hook)


def main(argv):
    capsule_dir, forbidden_root = os.path.abspath(argv[0]), os.path.abspath(argv[1])
    out, inp = sys.stdout.buffer, sys.stdin.buffer
    sys.stdout = sys.stderr
    sys.dont_write_bytecode = True
    manifest, msha, entry_path, func = verify_capsule(capsule_dir)
    install_guard(forbidden_root, capsule_dir, manifest["files"].keys())
    sys.path.insert(0, capsule_dir)     # sibling modules importable (still must be hashed)
    spec =importlib.util.spec_from_file_location("capsule_policy", entry_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    policy = getattr(mod, func)(capsule_dir)
    write_msg(out, {"manifest_sha256": np.array(msha), "policy_id": np.array(str(manifest.get("policy_id")))})
    while True:
        obs = read_msg(inp)
        if obs is None:
            break
        if set(obs) != set(OBS_KEYS):
            raise RuntimeError(f"unexpected obs keys {sorted(obs)}")
        res = policy.act(dict(obs))
        reply = {k: np.asarray(res[k], dtype=np.float64) for k in OUT_KEYS}
        if "raw" in res and res["raw"] is not None:
            reply["raw"] = np.asarray(res["raw"], dtype=np.float64)
        write_msg(out, reply)


if __name__ == "__main__":
    main(sys.argv[1:])
