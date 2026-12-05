"""Portable run configuration (new in the release; replaces hard-coded study directories).

Two modes:
  fixture            (default) invented seeds 101-104 and tiny sizes (6 fit / 4 calibration
                     episodes, 3 evaluation groups, 50 bootstrap draws); any explicit run directory.
  archival-official  the completed study's seeds/sizes (47201-47204; 192/128/256/5000). Requires
                     `--archival-official-rerun` on EVERY stage invocation plus `--protocol FILE`
                     whose SHA-256 equals the frozen run digest. Not authorized by this release.

An existing receipt, lock or directory never switches a stage into official mode, and a source
receipt written for another mode/seed set is rejected. All refusals happen before any RNG.
"""
import argparse
import os
from dataclasses import asdict, dataclass
from typing import Optional

from . import config as K

FIXTURE = "fixture"
OFFICIAL = "archival-official"

FIXTURE_SIZES = dict(fit_seed=101, fit_e=6, fit_e_persistent=3, cal_seed=102, cal_e=4, cal_e_persistent=2,
                     eval_seed=103, eval_groups=3, boot_seed=104, boot_draws=50)
OFFICIAL_SIZES = dict(fit_seed=K.FIT_SEED, fit_e=K.FIT_E, fit_e_persistent=K.FIT_E_PERSISTENT,
                      cal_seed=K.CAL_SEED, cal_e=K.CAL_E, cal_e_persistent=K.CAL_E_PERSISTENT,
                      eval_seed=K.EVAL_SEED, eval_groups=K.EVAL_GROUPS,
                      boot_seed=K.BOOT_SEED, boot_draws=K.BOOT_DRAWS)


@dataclass(frozen=True)
class RunConfig:
    run_dir: str
    mode: str = FIXTURE
    protocol: Optional[str] = None
    expected_protocol_sha256: Optional[str] = None
    fit_seed: int = FIXTURE_SIZES["fit_seed"]
    fit_e: int = FIXTURE_SIZES["fit_e"]
    fit_e_persistent: int = FIXTURE_SIZES["fit_e_persistent"]
    cal_seed: int = FIXTURE_SIZES["cal_seed"]
    cal_e: int = FIXTURE_SIZES["cal_e"]
    cal_e_persistent: int = FIXTURE_SIZES["cal_e_persistent"]
    eval_seed: int = FIXTURE_SIZES["eval_seed"]
    eval_groups: int = FIXTURE_SIZES["eval_groups"]
    boot_seed: int = FIXTURE_SIZES["boot_seed"]
    boot_draws: int = FIXTURE_SIZES["boot_draws"]

    # ---- locations inside the explicit run directory ----
    @property
    def receipts(self):
        return os.path.join(self.run_dir, "receipts")

    @property
    def outputs(self):
        return os.path.join(self.run_dir, "outputs")

    @property
    def results(self):
        return os.path.join(self.run_dir, "results")

    @property
    def source_receipt(self):
        return os.path.join(self.receipts, "source_receipt.json")

    @property
    def fit_freeze(self):
        return os.path.join(self.receipts, "fit_freeze.json")

    @property
    def eval_started(self):
        return os.path.join(self.receipts, "eval_started.json")

    @property
    def eval_receipt(self):
        return os.path.join(self.receipts, "eval_receipt.json")

    @property
    def score_receipt(self):
        return os.path.join(self.receipts, "score_receipt.json")

    @property
    def eval_dir(self):
        return os.path.join(self.outputs, "eval")

    def describe(self) -> dict:
        d = asdict(self)
        for k in ("run_dir", "protocol", "expected_protocol_sha256"):
            d.pop(k)
        return d


def sizes(cfg: RunConfig) -> dict:
    return {k: getattr(cfg, k) for k in FIXTURE_SIZES}


def fixture_config(run_dir, protocol=None, expected_protocol_sha256=None) -> RunConfig:
    return RunConfig(run_dir=str(run_dir), protocol=str(protocol) if protocol else None,
                     expected_protocol_sha256=expected_protocol_sha256)


def official_config(run_dir, protocol, expected_protocol_sha256=K.PROTOCOL_SHA256) -> RunConfig:
    return RunConfig(run_dir=str(run_dir), mode=OFFICIAL, protocol=str(protocol) if protocol else None,
                     expected_protocol_sha256=expected_protocol_sha256, **OFFICIAL_SIZES)


def assert_authorized(cfg: RunConfig) -> None:
    """Fail closed before any RNG."""
    s = sizes(cfg)
    seeds = {s["fit_seed"], s["cal_seed"], s["eval_seed"], s["boot_seed"]}
    uses_official = bool(seeds & set(K.OFFICIAL_SEEDS)) or s["eval_groups"] == K.EVAL_GROUPS \
        or (s["fit_e"], s["cal_e"]) == (K.FIT_E, K.CAL_E)
    if cfg.mode == FIXTURE:
        if uses_official:
            raise SystemExit("REFUSED: official seeds/sizes requested without --archival-official-rerun")
        return
    if cfg.mode != OFFICIAL:
        raise SystemExit(f"REFUSED: unknown mode {cfg.mode!r}")
    if s != OFFICIAL_SIZES:
        raise SystemExit("REFUSED: archival-official mode must use exactly the frozen seeds/sizes")
    if not cfg.protocol:
        raise SystemExit("REFUSED: archival-official mode requires --protocol")
    if not cfg.expected_protocol_sha256:
        raise SystemExit("REFUSED: archival-official mode requires an expected protocol hash")


def parse_args(argv=None, prog=None) -> RunConfig:
    p = argparse.ArgumentParser(prog=prog, description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True, help="explicit directory for receipts/outputs/results")
    p.add_argument("--protocol", default=None, help="protocol file to hash (required in archival-official mode)")
    p.add_argument("--expected-protocol-sha256", default=None,
                   help="expected protocol hash; official default = frozen run hash (the released "
                        "sanitized PROTOCOL.md does NOT match it)")
    p.add_argument("--archival-official-rerun", action="store_true",
                   help="explicitly use the completed study's official seeds/sizes (not authorized by default)")
    a = p.parse_args(argv)
    if a.archival_official_rerun:
        cfg = official_config(a.run_dir, a.protocol, a.expected_protocol_sha256 or K.PROTOCOL_SHA256)
    else:
        cfg = fixture_config(a.run_dir, a.protocol, a.expected_protocol_sha256)
    assert_authorized(cfg)
    return cfg
