"""Learned volatility model for Stage 4 (prespecified in PLAN.md).

At decision t of an hour it has read the last 240 minutes and the hour so far, minute by minute:

    h          = GRU(inputs up to minute p0 + t - 1)              memory built from data
    s_0        = W h                                               latent state
    log var_k  = D([s_k, time of day of future minute k])          forecast for each remaining minute
    s_{k+1}    = s_k + MLP([s_k, time of day of future minute k])  learned latent dynamics

Inputs per minute: scaled return, scaled log squared return, standardized log volume, trade imbalance,
and time of day (sine and cosine at one and two cycles per day). Trained by the Gaussian negative
log-likelihood of the returns, a proper score for variance forecasts.
"""

import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from volatility import EXPOSED, LEARN_FIT, N, Market, month_of

CONTEXT = 240
N_TOD = 4
N_INPUTS = 4 + N_TOD
LOG_EPS = 0.01  # bps^2 added inside log r^2


def tod_features(minute_of_day: np.ndarray) -> np.ndarray:
    angle = 2.0 * np.pi * np.asarray(minute_of_day) / 1440.0
    return np.stack([np.sin(angle), np.cos(angle), np.sin(2 * angle), np.cos(2 * angle)], axis=-1).astype(np.float32)


@dataclass(frozen=True)
class InputScaling:
    r_sd: float
    lr2_mean: float
    lr2_sd: float
    lv_mean: float
    lv_sd: float


def fit_scaling(market: Market, months=LEARN_FIT) -> InputScaling:
    mask = market.observed & np.isin(month_of(market.minute), months)
    lr2 = np.log(market.r[mask] ** 2 + LOG_EPS)
    lv = market.log_volume[mask]
    return InputScaling(float(market.r[mask].std()), float(lr2.mean()), float(lr2.std()), float(lv.mean()), float(lv.std()))


def minute_inputs(market: Market, s: InputScaling) -> np.ndarray:
    """Inputs for every minute, shape (T, 8)."""
    return np.column_stack([
        market.r / s.r_sd,
        (np.log(market.r**2 + LOG_EPS) - s.lr2_mean) / s.lr2_sd,
        (market.log_volume - s.lv_mean) / s.lv_sd,
        market.imbalance,
        tod_features(market.minute_of_day),
    ]).astype(np.float32)


class VolWorldModel(nn.Module):
    def __init__(self, hidden: int = 32, latent: int = 16, width: int = 32, n_inputs: int = N_INPUTS):
        super().__init__()
        self.hidden = hidden
        self.encoder = nn.GRU(n_inputs, hidden, batch_first=True)
        self.to_latent = nn.Linear(hidden, latent)
        self.transition = nn.Sequential(nn.Linear(latent + N_TOD, width), nn.Tanh(), nn.Linear(width, latent))
        self.decoder = nn.Linear(latent + N_TOD, 1)

    def rollout(self, h: torch.Tensor, tod: torch.Tensor) -> torch.Tensor:
        """h (B, hidden), tod (B, steps, 4) -> log variance of each future minute, (B, steps)."""
        s = self.to_latent(h)
        out = []
        for k in range(tod.shape[1]):
            z = torch.cat([s, tod[:, k]], dim=-1)
            out.append(self.decoder(z)[:, 0])
            s = s + self.transition(z)
        return torch.stack(out, dim=1) if out else h.new_zeros(h.shape[0], 0)


def _windows(inputs: np.ndarray, p0: np.ndarray, start: int, length: int) -> torch.Tensor:
    return torch.from_numpy(inputs[p0[:, None] + np.arange(start, start + length)])


def _hour_states(model: VolWorldModel, inputs: np.ndarray, p0: np.ndarray) -> torch.Tensor:
    """Memory after minute p0 + t - 1 for t = 0..59, shape (H, 60, hidden)."""
    states, _ = model.encoder(_windows(inputs, p0, -CONTEXT, CONTEXT + N - 1))
    return states[:, CONTEXT - 1:CONTEXT - 1 + N]


def _nll(model, inputs, tod_all, r, p0, times):
    """Mean Gaussian negative log-likelihood of the exposed moves forecast from decision times `times`."""
    states = _hour_states(model, inputs, p0)[:, torch.as_tensor(times)]  # (B, T, hidden)
    steps = EXPOSED - int(times.min())
    offset = times[None, :, None] + np.arange(steps)[None, None, :]  # (1, T, S): exposed move index
    valid = torch.from_numpy(offset < EXPOSED)
    minute = p0[:, None, None] + np.minimum(offset, EXPOSED - 1)
    tod = torch.from_numpy(tod_all[minute])
    r2 = torch.from_numpy((r[minute] ** 2).astype(np.float32))
    b, t_count = len(p0), len(times)
    logvar = model.rollout(states.reshape(b * t_count, -1), tod.reshape(b * t_count, steps, N_TOD)).reshape(b, t_count, steps)
    loss = 0.5 * (logvar + r2 * torch.exp(-logvar))
    return loss[valid.expand(b, -1, -1)].mean()


def train_vol_model(market: Market, inputs: np.ndarray, fit_p0: np.ndarray, stop_p0: np.ndarray, seed: int,
                    max_steps: int = 3000, batch_size: int = 64, times_per_batch: int = 8, lr: float = 3e-3,
                    eval_every: int = 50, patience: int = 8, n_stop: int = 1500, clip_norm: float | None = None):
    """Adam on fit hours; early stopping on the stop hours' likelihood at decision times 0, 15, 30, 45.

    clip_norm (Stage 4b) clips the gradient norm; None (Stage 4) leaves training unchanged.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tod_all = tod_features(market.minute_of_day)
    model = VolWorldModel(n_inputs=inputs.shape[1])
    with torch.no_grad():
        model.decoder.bias.fill_(float(np.log(np.mean(market.r[fit_p0[:, None] + np.arange(EXPOSED)] ** 2))))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    stop = np.sort(rng.choice(stop_p0, size=min(n_stop, len(stop_p0)), replace=False))
    eval_times = np.array([0, 15, 30, 45])

    def stop_loss():
        with torch.no_grad():
            parts = [(_nll(model, inputs, tod_all, market.r, chunk, eval_times).item(), len(chunk))
                     for chunk in np.array_split(stop, max(1, len(stop) // 250))]
        return sum(v * n for v, n in parts) / sum(n for _, n in parts)

    best, best_state, since_best, step = float("inf"), copy.deepcopy(model.state_dict()), 0, 0
    while step < max_steps and since_best < patience:
        p0 = rng.choice(fit_p0, size=batch_size, replace=False)
        times = np.sort(rng.choice(EXPOSED, size=times_per_batch, replace=False))
        loss = _nll(model, inputs, tod_all, market.r, p0, times)
        optimizer.zero_grad()
        loss.backward()
        if clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        optimizer.step()
        step += 1
        if step % eval_every == 0:
            current = stop_loss()
            if current < best - 1e-5:
                best, best_state, since_best = current, copy.deepcopy(model.state_dict()), 0
            else:
                since_best += 1
    model.load_state_dict(best_state)
    model.eval()
    return model, {"steps": step, "stop_nll": best, "parameters": sum(p.numel() for p in model.parameters())}


class LearnedVolForecaster:
    """forecast(t): exp of the model's log variance for the remaining exposed moves of each hour."""

    def __init__(self, model: VolWorldModel, inputs: np.ndarray, chunk: int = 1000):
        self.model, self.inputs, self.chunk = model, inputs, chunk

    def prepare(self, market, p0):
        with torch.no_grad():
            self.states = torch.cat([_hour_states(self.model, self.inputs, part)
                                     for part in np.array_split(p0, max(1, len(p0) // self.chunk))])
        self.tod = torch.from_numpy(tod_features(market.minute_of_day[p0[:, None] + np.arange(EXPOSED)]))

    def forecast(self, t):
        with torch.no_grad():
            logvar = self.model.rollout(self.states[:, t], self.tod[:, t:])
        return torch.exp(logvar).double().numpy()


class EnsembleVolForecaster:
    """Stage 4b: average of member forecasters' variances, times a level-calibration scale."""

    def __init__(self, members: list, scale: float = 1.0):
        self.members, self.scale = members, scale

    def prepare(self, market, p0):
        for member in self.members:
            member.prepare(market, p0)

    def forecast(self, t):
        return self.scale * np.mean([member.forecast(t) for member in self.members], axis=0)


def level_scale(forecaster, market: Market, p0: np.ndarray, times=(0, 15, 30, 45)) -> float:
    """QLIKE-optimal multiplicative scale: mean of realized over forecast total variance of the remaining moves."""
    forecaster.prepare(market, p0)
    moves2 = market.r[p0[:, None] + np.arange(EXPOSED)] ** 2
    ratios = [moves2[:, t:].sum(axis=1) / forecaster.forecast(t).sum(axis=1) for t in times]
    return float(np.mean(ratios))


def one_step_variances(model: VolWorldModel, inputs: np.ndarray, market: Market, p0: np.ndarray,
                       lookback: int = 15) -> np.ndarray:
    """One-minute-ahead variance forecasts for the `lookback` minutes before each hour, shape (H, lookback)."""
    out = []
    for part in np.array_split(p0, max(1, len(p0) // 1000)):
        with torch.no_grad():
            states, _ = model.encoder(_windows(inputs, part, -CONTEXT - lookback, CONTEXT + lookback - 1))
            h = states[:, CONTEXT - 1:]  # memory after minute i - 1 for i = p0 - lookback .. p0 - 1
            tod = torch.from_numpy(tod_features(market.minute_of_day[part[:, None] + np.arange(-lookback, 0)]))
            z = torch.cat([model.to_latent(h), tod], dim=-1)
            out.append(torch.exp(model.decoder(z)[..., 0]).double().numpy())
    return np.vstack(out)
