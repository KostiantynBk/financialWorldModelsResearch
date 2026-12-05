"""The two learned arms' models, fitted on the development panel ONLY.

D (DirectModel): ridge regressions predicting a candidate's E[log(1+R20)] and E[MDD20] directly from the shared
candidate inputs. P (PathModel): a fitted joint dynamics model that samples multi-asset 20-session paths; every
candidate is scored on the same path bank through `paths.evaluate`, the evaluator that also builds D's labels.

Both are deliberately tiny plumbing models; their limitations are listed in PROTOCOL.md. Neither sees validation
or evaluation data: `DevPanel` is materialized from a PolicyContext at the last development close.
"""
from __future__ import annotations

import hashlib
import math
import random
from array import array
from dataclasses import asdict, dataclass

from synthledger import Ledger

from .features import HOLD, LOOKBACK, Snapshot, build_menu, candidate_features, weight_vector
from .numeric import digest, mean, median, ridge, seed_for, stdev
from .paths import HORIZON, bank_estimates, evaluate, growth_from_returns

SEEDS = (11, 22, 33)  # averaged, never picked (contract v2 section 3)
MIN_ANCHOR = 130  # first training anchor (needs >= MIN_BETA_OBS history)


class DevPanel:
    """Total returns of the development universe for sessions 1..dev_end, taken from a PolicyContext bounded at
    dev_end. Training utilities receive only this object."""

    def __init__(self, ctx):
        self.end = ctx.t
        self.names = tuple(sorted(ctx.members_now))
        self.sectors = dict(ctx.sectors)
        self.rets = {n: list(ctx.total_returns(n, ctx.t)) for n in self.names}
        for n, r in self.rets.items():
            if len(r) != self.end or any(x is None for x in r):
                raise ValueError(f"development panel needs complete returns for {n}")

    @classmethod
    def from_market(cls, market, dev_end):
        led = Ledger(market, "DEV-PANEL")
        while led.t < dev_end:
            led.advance()
        return cls(led.policy_context())

    def r(self, n, s):
        return self.rets[n][s - 1] if 1 <= s <= self.end else None

    def snapshot(self, a) -> Snapshot:
        raw = {n: [self.r(n, s) for s in range(a - LOOKBACK + 1, a + 1)] for n in self.names}
        return Snapshot.from_returns(a, self.names, self.sectors, raw, {})

    def forward_growth(self, a, names):
        """Growth from the fill at a+1 through a+1+HORIZON. Purged: the whole window must end by dev_end."""
        if a + 1 + HORIZON > self.end:
            raise ValueError("label window crosses the end of development (purge)")
        return growth_from_returns([[self.r(n, s) for n in names] for s in range(a + 2, a + 2 + HORIZON)])

    def digest(self):
        return digest({"end": self.end, "rets": self.rets})


# ------------------------------------------------------------------------------------------------ D
@dataclass(frozen=True)
class DirectConfig:
    ridge: float
    anchor_step: int = 5
    subsample: float = 0.8


class DirectModel:
    kind = "D"

    def __init__(self, config: DirectConfig):
        self.config = config
        self.fitted = False

    def anchors(self, panel):
        return range(MIN_ANCHOR, panel.end - HORIZON, self.config.anchor_step)

    def fit(self, panel: DevPanel):
        rows = []
        for a in self.anchors(panel):
            snap = panel.snapshot(a)
            growth = panel.forward_growth(a, snap.names)
            for c in build_menu(snap):
                if c.label == HOLD:
                    continue
                y_log, y_mdd = evaluate(weight_vector(snap, c), growth)
                rows.append((candidate_features(snap, c), y_log, y_mdd))
        p = len(rows[0][0])
        self.mu = [mean(r[0][j] for r in rows) for j in range(p)]
        self.sd = [stdev(r[0][j] for r in rows) or 1.0 for j in range(p)]
        xs = [self._scale(r[0]) for r in rows]
        self.coef = []
        for seed in SEEDS:
            idx = sorted(random.Random(seed).sample(range(len(rows)), round(self.config.subsample * len(rows))))
            self.coef.append((ridge([xs[i] for i in idx], [rows[i][1] for i in idx], self.config.ridge),
                              ridge([xs[i] for i in idx], [rows[i][2] for i in idx], self.config.ridge)))
        self.n_rows, self.n_anchors = len(rows), len(self.anchors(panel))
        self.fitted = True
        return self

    def _scale(self, x):
        return [(v - m) / s for v, m, s in zip(x, self.mu, self.sd)]

    def estimate(self, snap, cands, t):
        out = []
        for c in cands:
            x = [1.0] + self._scale(candidate_features(snap, c))
            el = mean(sum(b * v for b, v in zip(cl, x)) for cl, _ in self.coef)
            em = mean(sum(b * v for b, v in zip(cm, x)) for _, cm in self.coef)
            out.append((el, min(max(em, 0.0), 0.999)))
        return out, {}

    def params(self):
        return {"kind": "D", "config": asdict(self.config), "mu": self.mu, "sd": self.sd, "coef": self.coef,
                "rows": self.n_rows, "anchors": self.n_anchors}


# ------------------------------------------------------------------------------------------------ P
@dataclass(frozen=True)
class PathConfig:
    lam: float  # EWMA persistence of the market-factor variance
    n_paths: int = 200  # per seed; three seeds -> 3 * n_paths joint paths per decision


class PathModel:
    """Market factor m_t = EW return: AR(1) mean, EWMA variance (persistence lam); stock i: r = beta_i m + s_i u_i.
    Joint shocks: a whole development DATE (z_t, u_1t..u_Nt) is drawn at once, so co-movement across stocks and
    sectors is preserved; volatility evolves along each path. Names absent from development get the median beta and
    residual scale with independent N(0,1) residuals (labeled limitation). No alpha (intercepts set to 0)."""
    kind = "P"

    def __init__(self, config: PathConfig):
        self.config = config
        self.fitted = False

    def _filter(self, m, var0):
        """EWMA variance filter on AR(1) innovations; returns per-date (eps, var) and the next-step variance."""
        lam, var, eps_prev, out = self.config.lam, var0, None, []
        for i, x in enumerate(m):
            if eps_prev is not None:
                var = lam * var + (1 - lam) * eps_prev ** 2
            prev = m[i - 1] if i else self.mu
            eps = x - self.mu - self.phi * (prev - self.mu)
            out.append((eps, var))
            eps_prev = eps
        return out, lam * var + (1 - lam) * eps_prev ** 2

    def fit(self, panel: DevPanel):
        names, T = panel.names, panel.end
        m = [mean(panel.r(n, s) for n in names) for s in range(1, T + 1)]
        self.mu = mean(m)
        d0, d1 = [x - self.mu for x in m[:-1]], [x - self.mu for x in m[1:]]
        self.phi = sum(a * b for a, b in zip(d0, d1)) / sum(a * a for a in d0)
        filt, _ = self._filter(m, stdev(m[:60]) ** 2)
        self.beta, self.s, resid = {}, {}, {}
        mm = mean(m)
        for n in names:
            r = [panel.r(n, s) for s in range(1, T + 1)]
            mr = mean(r)
            b = sum((x - mr) * (y - mm) for x, y in zip(r, m)) / sum((y - mm) ** 2 for y in m)
            e = [x - b * y for x, y in zip(r, m)]
            self.beta[n], self.s[n] = b, stdev(e)
            resid[n] = [x / self.s[n] for x in e]
        self.shocks = [(filt[i][0] / math.sqrt(filt[i][1]), {n: resid[n][i] for n in names}) for i in range(60, T)]
        self.beta_med, self.s_med = median(self.beta.values()), median(self.s.values())
        self.fitted = True
        return self

    def sample(self, snap: Snapshot, seed: int, n_paths: int):
        """n_paths joint paths over steps t+1..t+1+HORIZON; returns growth relative to the fill at t+1. The first
        step (t -> t+1) only advances the state: targets are set at the fill, so it does not enter the evaluation
        (approximation for HOLD, whose weights also drift during that step)."""
        rng = random.Random(seed)
        m_hist = snap.market
        _, var_next = self._filter(m_hist, stdev(m_hist[:60]) ** 2)
        m_last = m_hist[-1]
        eps_last = m_last - self.mu - self.phi * (m_hist[-2] - self.mu)
        names = snap.names
        known = [n in self.beta for n in names]
        betas = [self.beta.get(n, self.beta_med) for n in names]
        scales = [self.s.get(n, self.s_med) for n in names]
        lam, bank = self.config.lam, []
        for _ in range(n_paths):
            var, m_prev, eps = var_next, m_last, eps_last
            g, g1, path = [1.0] * len(names), None, []
            for step in range(HORIZON + 1):
                if step:
                    var = lam * var + (1 - lam) * eps ** 2
                z, u = self.shocks[rng.randrange(len(self.shocks))]
                eps = math.sqrt(var) * z
                m = self.mu + self.phi * (m_prev - self.mu) + eps
                g = [gi * (1.0 + max(-0.95, b * m + s * (u[n] if k else rng.gauss(0, 1))))
                     for gi, b, s, n, k in zip(g, betas, scales, names, known)]
                m_prev = m
                if step == 0:
                    g1 = g
                else:
                    path.append([a / b for a, b in zip(g, g1)])
            bank.append(path)
        return bank

    def bank(self, snap, t):
        """The common path bank for decision t: three seeded banks pooled (seeds averaged, never picked)."""
        banks = [self.sample(snap, seed_for("P-paths", s, t), self.config.n_paths) for s in SEEDS]
        h = hashlib.sha256()
        for b in banks:
            for path in b:
                for g in path:
                    h.update(array("d", g).tobytes())
        return [p for b in banks for p in b], h.hexdigest()

    def estimate(self, snap, cands, t):
        pooled, dig = self.bank(snap, t)
        out = [bank_estimates(weight_vector(snap, c), pooled) for c in cands]
        return out, {"path_bank_digest": dig, "n_paths": len(pooled), "assets": list(snap.names)}

    def params(self):
        return {"kind": "P", "config": asdict(self.config), "mu": self.mu, "phi": self.phi, "beta": self.beta,
                "s": self.s, "n_shock_dates": len(self.shocks)}
