"""Step 2 of the private weekly BTC-or-cash study: a direct neural forecast and a learned path (world) model.

Both arms read the same 84 completed UTC days before the 00:00 cutoff: daily close-to-close log return, log daily
realized variance (from completed hourly returns), log daily volume and the known weekday (sine, cosine). Learning
targets are the seven daily increments between the 01:00 marks (their sum is R; D comes from the same path).

- Direct: GRU(16) encoder; an MLP head gives E[R], E[D] (squared error on training-standardized targets) and the
  logits of P(R > 0) and P(D > 10%) (binary cross-entropy); the four losses have equal weight.
- Path model: GRU(16) encoder of the same size; a GRU-cell decoder reads the previous daily increment and the known
  weekday and outputs a Student-t (5 degrees of freedom) location and positive scale for the next increment.
  Trained by the seven-step conditional log likelihood (observed previous increments); at inference each next
  increment is SAMPLED and the sample, never the observed future, is fed back.
"""

import copy
import hashlib
import time

import numpy as np
import torch
from torch import nn

from weekly import DAY, HOUR, Hourly, targets, week_marks

HISTORY_DAYS = 84
HIDDEN = 16
NU = 5.0
N_IN = 5  # return, log RV, log volume, weekday sin, weekday cos
EPS_RV = 1e-10
STUDY_ID = "btc-weekly-timing"
CONFIG = {"lr": 1e-3, "clip": 1.0, "batch": 32, "max_updates": 2000, "eval_every": 50, "patience": 8,
          "stop_weeks": 26, "paths_per_seed": 4096, "seeds": [11, 22, 33], "drawdown_event": 0.10}


# ---------------------------------------------------------------- daily inputs and targets

def weekday_features(day_start) -> np.ndarray:
    wd = ((np.asarray(day_start) // DAY) + 3) % 7  # 1970-01-01 was a Thursday -> Monday = 0
    angle = 2 * np.pi * wd / 7.0
    return np.stack([np.sin(angle), np.cos(angle)], axis=-1)


class Daily:
    """Per UTC day d (00:00 to 24:00): close, log return, log realized variance, log volume; NaN if unavailable."""

    def __init__(self, h: Hourly):
        self.h = h
        first = h.t0 + (-h.t0) % DAY
        self.days = np.arange(first, h.t0 + h.n * HOUR - DAY + 1, DAY)
        close = np.array([h.last_close(int(d) + DAY) for d in self.days])
        self.ret = np.concatenate([[np.nan], np.diff(np.log(close))])
        self.logrv = np.array([np.log(h.realized_vol(int(d) + DAY, 1) ** 2 + EPS_RV) for d in self.days])
        vol = np.array([np.nansum(h.volume[h.index(int(d)):h.index(int(d)) + 24]) for d in self.days])
        self.logvol = np.log1p(vol)

    def window(self, cutoff: int) -> np.ndarray:
        """The 84 completed days before the cutoff, (84, 3) raw numeric features (weekday added separately)."""
        j = int((cutoff - self.days[0]) // DAY)
        if j - HISTORY_DAYS < 1 or j > len(self.days):
            return np.full((HISTORY_DAYS, 3), np.nan)
        sl = slice(j - HISTORY_DAYS, j)
        return np.column_stack([self.ret[sl], self.logrv[sl], self.logvol[sl]])


def origin_rows(daily: Daily, origins):
    """Raw inputs (N, 84, 3), weekday features (N, 84, 2), increments (N, 7), R, D and target weekdays (N, 7, 2)."""
    x, wd, inc, R, D, twd, keep = [], [], [], [], [], [], []
    for o in origins:
        o = int(o)
        w = daily.window(o)
        m = week_marks(daily.h, o)
        if not (np.isfinite(w).all() and np.isfinite(m).all()):
            continue
        r, d, i = targets(m)
        x.append(w)
        wd.append(weekday_features(o - DAY * np.arange(HISTORY_DAYS, 0, -1)))
        inc.append(i)
        R.append(r)
        D.append(d)
        twd.append(weekday_features(o + DAY * np.arange(1, 8)))  # the day each increment ends
        keep.append(o)
    return {"x": np.array(x), "wd": np.array(wd), "inc": np.array(inc), "R": np.array(R), "D": np.array(D),
            "twd": np.array(twd), "origins": np.array(keep)}


def split_origins(data_start: int, cutoff: int, stop_weeks: int = CONFIG["stop_weeks"]):
    """Fit origins: labels end before the stop span; stop origins: start in the stop span, labels end before the
    cutoff. Seven-day labels end at origin + 1 h + 7 days; none crosses the boundary or the cutoff."""
    first = data_start + (HISTORY_DAYS + 2) * DAY
    stop_start = cutoff - stop_weeks * 7 * DAY
    origins = np.arange(first, cutoff, DAY)
    end = origins + HOUR + 7 * DAY
    return origins[end < stop_start], origins[(origins >= stop_start) & (end < cutoff)], stop_start


class Scaling:
    """Training-span standardization of inputs and targets (fit origins only)."""

    def __init__(self, rows):
        flat = rows["x"].reshape(-1, 3)
        self.x_mu, self.x_sd = flat.mean(axis=0), flat.std(axis=0)
        self.inc_sd = float(rows["inc"].std())
        self.r_mu, self.r_sd = float(rows["R"].mean()), float(rows["R"].std())
        self.d_mu, self.d_sd = float(rows["D"].mean()), float(rows["D"].std())

    def inputs(self, rows):
        z = (rows["x"] - self.x_mu) / self.x_sd
        return torch.tensor(np.concatenate([z, rows["wd"]], axis=-1), dtype=torch.float32)

    def as_dict(self):
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.__dict__.items()}


# ---------------------------------------------------------------- models

class DirectModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.GRU(N_IN, HIDDEN, batch_first=True)
        self.head = nn.Sequential(nn.Linear(HIDDEN, 48), nn.Tanh(), nn.Linear(48, 4))

    def forward(self, x):
        _, h = self.encoder(x)
        return self.head(h[0])  # standardized E[R], E[D], logit P(R>0), logit P(D>10%)


class PathModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.GRU(N_IN, HIDDEN, batch_first=True)
        self.cell = nn.GRUCell(1 + 2, HIDDEN)
        self.out = nn.Linear(HIDDEN, 2)

    def step(self, h, prev, wd):
        h = self.cell(torch.cat([prev, wd], dim=-1), h)
        loc, raw = self.out(h).unbind(-1)
        return h, loc, nn.functional.softplus(raw) + 1e-3

    def log_likelihood(self, x, inc_std, twd):
        """Seven-step conditional log likelihood, conditioning on the observed previous increments."""
        _, h = self.encoder(x)
        h = h[0]
        prev = torch.zeros(len(x), 1)
        total = 0.0
        for k in range(7):
            h, loc, scale = self.step(h, prev, twd[:, k])
            total = total + torch.distributions.StudentT(NU, loc, scale).log_prob(inc_std[:, k])
            prev = inc_std[:, k:k + 1]
        return total / 7.0


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())


def build(arm: str, seed: int):
    torch.manual_seed(seed)
    return DirectModel() if arm == "direct" else PathModel()


def _tensors(rows, sc):
    return (sc.inputs(rows), torch.tensor((rows["R"] - sc.r_mu) / sc.r_sd, dtype=torch.float32),
            torch.tensor((rows["D"] - sc.d_mu) / sc.d_sd, dtype=torch.float32),
            torch.tensor(rows["R"] > 0, dtype=torch.float32),
            torch.tensor(rows["D"] > CONFIG["drawdown_event"], dtype=torch.float32),
            torch.tensor(rows["inc"] / sc.inc_sd, dtype=torch.float32), torch.tensor(rows["twd"], dtype=torch.float32))


def loss(arm, model, t, idx):
    x, r, d, up, dd, inc, twd = (v[idx] for v in t)
    if arm == "direct":
        out = model(x)
        bce = nn.functional.binary_cross_entropy_with_logits
        return ((out[:, 0] - r) ** 2).mean() + ((out[:, 1] - d) ** 2).mean() + bce(out[:, 2], up) + bce(out[:, 3], dd)
    return -model.log_likelihood(x, inc, twd).mean()


def train(arm: str, seed: int, fit_rows, stop_rows, sc):
    model = build(arm, seed)
    opt = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"])
    rng = np.random.default_rng(seed)
    tf, tst = _tensors(fit_rows, sc), _tensors(stop_rows, sc)
    all_stop = np.arange(len(stop_rows["R"]))

    def stop_loss():
        with torch.no_grad():
            return float(loss(arm, model, tst, all_stop))

    start = time.time()
    best, best_state, since, step, curve = float("inf"), copy.deepcopy(model.state_dict()), 0, 0, []
    while step < CONFIG["max_updates"] and since < CONFIG["patience"]:
        idx = rng.choice(len(fit_rows["R"]), size=CONFIG["batch"], replace=False)
        value = loss(arm, model, tf, idx)
        opt.zero_grad()
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG["clip"])
        opt.step()
        step += 1
        if step % CONFIG["eval_every"] == 0:
            current = stop_loss()
            curve.append((step, current))
            if np.isfinite(current) and current < best - 1e-6:
                best, best_state, since = current, copy.deepcopy(model.state_dict()), 0
            else:
                since += 1
    model.load_state_dict(best_state)
    model.eval()
    finite = bool(np.isfinite(best) and all(torch.isfinite(p).all() for p in model.parameters()))
    return model, {"arm": arm, "seed": seed, "updates": step, "stop_loss": best, "finite": finite,
                   "parameters": parameter_count(model), "seconds": time.time() - start, "curve": curve}


# ---------------------------------------------------------------- forecasts

def direct_forecast(models, rows, sc):
    """Seed-averaged E[R], E[D] (clipped to [0, 1]) and probabilities."""
    x = sc.inputs(rows)
    with torch.no_grad():
        outs = [m(x).numpy() for m in models]
    er = np.mean([sc.r_mu + sc.r_sd * o[:, 0] for o in outs], axis=0)
    ed = np.clip(np.mean([sc.d_mu + sc.d_sd * o[:, 1] for o in outs], axis=0), 0.0, 1.0)
    p_up = np.mean([1 / (1 + np.exp(-o[:, 2])) for o in outs], axis=0)
    p_dd = np.mean([1 / (1 + np.exp(-o[:, 3])) for o in outs], axis=0)
    return {"ER": er, "ED": ed, "P_up": p_up, "P_dd": p_dd}


def mc_seed(seed: int, timestamp: int) -> int:
    """Monte Carlo randomness fixed by study ID, model seed and decision timestamp."""
    return int.from_bytes(hashlib.sha256(f"{STUDY_ID}|{seed}|{timestamp}".encode()).digest()[:8], "little") % (2 ** 63)


def _student_t(gen, n):
    """Student-t(5) draws from a seeded generator: normal / sqrt(chi-square(5) / 5)."""
    normal = torch.randn(n, generator=gen)
    chi2 = torch.randn(n, int(NU), generator=gen).pow(2).sum(dim=1)
    return normal / torch.sqrt(chi2 / NU)


def sample_paths(model, x1, twd1, sc, seed: int, timestamp: int, n: int):
    """n seven-day increment paths for one decision; each sampled increment is fed back (never observed data)."""
    gen = torch.Generator().manual_seed(mc_seed(seed, timestamp))
    with torch.no_grad():
        _, h = model.encoder(x1[None])
        h = h[0].expand(n, HIDDEN).contiguous()
        prev = torch.zeros(n, 1)
        out = []
        for k in range(7):
            h, loc, scale = model.step(h, prev, twd1[k][None].expand(n, 2))
            y = loc + scale * _student_t(gen, n)
            out.append(y)
            prev = y[:, None]
    return torch.stack(out, dim=1).numpy() * sc.inc_sd


def path_summary(inc_paths):
    """E[R], E[D], P(R>0), P(D>10%), and 5/25/75/95% quantiles of R and D from increment paths (n, 7)."""
    logm = np.concatenate([np.zeros((len(inc_paths), 1)), np.cumsum(inc_paths, axis=1)], axis=1)
    m = np.exp(logm)
    dd = (1 - m / np.maximum.accumulate(m, axis=1)).max(axis=1)
    r = logm[:, -1]
    q = [5, 25, 75, 95]
    return {"ER": float(r.mean()), "ED": float(dd.mean()), "P_up": float((r > 0).mean()),
            "P_dd": float((dd > CONFIG["drawdown_event"]).mean()), "R_q": np.percentile(r, q).tolist(),
            "D_q": np.percentile(dd, q).tolist()}


def path_forecast(models, rows, sc):
    """Pool equal numbers of paths per seed; the same paths serve both candidate actions."""
    x, twd = sc.inputs(rows), torch.tensor(rows["twd"], dtype=torch.float32)
    out = []
    for i, o in enumerate(rows["origins"]):
        paths = np.concatenate([sample_paths(m, x[i], twd[i], sc, seed, int(o), CONFIG["paths_per_seed"])
                                for m, seed in zip(models, CONFIG["seeds"])])
        out.append(path_summary(paths))
    return {k: np.array([s[k] for s in out]) for k in out[0]}
