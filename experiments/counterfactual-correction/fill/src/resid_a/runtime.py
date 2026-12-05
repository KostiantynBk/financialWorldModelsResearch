"""Portable run configuration (new in the release; replaces hard-coded study directories).

Two modes:
  fixture            (default) invented seeds 901/902/903 and tiny sizes; any empty run directory.
  archival-official  the completed study's seeds/sizes; requires the explicit
                     `--archival-official-rerun` flag on EVERY stage invocation, a protocol file
                     whose SHA-256 matches the expected hash, and receipts written in the same mode.

Nothing here authorizes a rerun by itself: an existing receipt, lock file or directory never
switches a stage into official mode. All refusals happen before any random generator is created.
"""
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from . import config as K

FIXTURE = "fixture"
OFFICIAL = "archival-official"


@dataclass(frozen=True)
class RunConfig:
    run_dir: Path
    mode: str = FIXTURE
    protocol: Optional[Path] = None
    protocol_lock: Optional[Path] = None
    expected_protocol_sha256: Optional[str] = None
    seed_train: int = K.FIXTURE_SEED_TRAIN
    seed_eval: int = K.FIXTURE_SEED_EVAL
    seed_boot: int = K.FIXTURE_SEED_BOOT
    n_train: int = K.FIXTURE_N_TRAIN
    n_eval: int = K.FIXTURE_N_EVAL
    n_boot: int = K.FIXTURE_N_BOOT

    @property
    def receipt_dir(self) -> Path:
        return self.run_dir / "receipts"

    @property
    def marker_dir(self) -> Path:
        return self.run_dir / "markers"

    @property
    def fit_dir(self) -> Path:
        return self.run_dir / "fit"

    @property
    def eval_dir(self) -> Path:
        return self.run_dir / "eval"

    def describe(self) -> dict:
        return {"mode": self.mode, "seed_train": self.seed_train, "seed_eval": self.seed_eval,
                "seed_boot": self.seed_boot, "n_train": self.n_train, "n_eval": self.n_eval,
                "n_boot": self.n_boot}


def fixture_config(run_dir, protocol=None, protocol_lock=None, expected_protocol_sha256=None) -> RunConfig:
    return RunConfig(run_dir=Path(run_dir), mode=FIXTURE,
                     protocol=Path(protocol) if protocol else None,
                     protocol_lock=Path(protocol_lock) if protocol_lock else None,
                     expected_protocol_sha256=expected_protocol_sha256)


def official_config(run_dir, protocol, protocol_lock=None,
                    expected_protocol_sha256=K.FROZEN_RUN_PROTOCOL_SHA256) -> RunConfig:
    return RunConfig(run_dir=Path(run_dir), mode=OFFICIAL,
                     protocol=Path(protocol) if protocol else None,
                     protocol_lock=Path(protocol_lock) if protocol_lock else None,
                     expected_protocol_sha256=expected_protocol_sha256,
                     seed_train=K.SEED_TRAIN, seed_eval=K.SEED_EVAL, seed_boot=K.SEED_BOOT,
                     n_train=K.N_TRAIN, n_eval=K.N_EVAL, n_boot=K.N_BOOT)


def assert_authorized(cfg: RunConfig) -> None:
    """Fail closed before any RNG: official seeds/sizes only in explicit official mode, and vice versa."""
    seeds = {cfg.seed_train, cfg.seed_eval, cfg.seed_boot}
    uses_official = bool(seeds & set(K.OFFICIAL_SEEDS)) or (cfg.n_train, cfg.n_eval) == (K.N_TRAIN, K.N_EVAL)
    if cfg.mode == FIXTURE:
        if uses_official:
            raise SystemExit("REFUSED: official seeds/sizes requested without --archival-official-rerun")
        return
    if cfg.mode != OFFICIAL:
        raise SystemExit(f"REFUSED: unknown mode {cfg.mode!r}")
    if (cfg.seed_train, cfg.seed_eval, cfg.seed_boot, cfg.n_train, cfg.n_eval, cfg.n_boot) != (
            K.SEED_TRAIN, K.SEED_EVAL, K.SEED_BOOT, K.N_TRAIN, K.N_EVAL, K.N_BOOT):
        raise SystemExit("REFUSED: archival-official mode must use exactly the frozen seeds/sizes")
    if cfg.protocol is None:
        raise SystemExit("REFUSED: archival-official mode requires --protocol")
    if not cfg.expected_protocol_sha256:
        raise SystemExit("REFUSED: archival-official mode requires an expected protocol hash")


def parse_args(argv=None, prog=None) -> RunConfig:
    p = argparse.ArgumentParser(prog=prog, description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True, type=Path,
                   help="explicit directory for receipts/markers/fit/eval (stage0 requires it empty or absent)")
    p.add_argument("--protocol", type=Path, default=None,
                   help="protocol file to hash (required in archival-official mode)")
    p.add_argument("--protocol-lock", type=Path, default=None,
                   help="optional JSON lock whose 'protocol_sha256' must equal the protocol hash")
    p.add_argument("--expected-protocol-sha256", default=None,
                   help="expected protocol hash; official default = frozen run hash (the released "
                        "sanitized PROTOCOL.md does NOT match it)")
    p.add_argument("--archival-official-rerun", action="store_true",
                   help="explicitly use the completed study's official seeds/sizes (not authorized by default)")
    a = p.parse_args(argv)
    if a.archival_official_rerun:
        cfg = official_config(a.run_dir, a.protocol, a.protocol_lock,
                              a.expected_protocol_sha256 or K.FROZEN_RUN_PROTOCOL_SHA256)
    else:
        cfg = fixture_config(a.run_dir, a.protocol, a.protocol_lock, a.expected_protocol_sha256)
    assert_authorized(cfg)
    return cfg
