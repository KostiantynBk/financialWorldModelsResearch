"""Private pilot: Transformer volatility forecasters with a direct head or a learned one-minute rollout head.

At decision t of an hour (t = 0..58) a model has read the 240 minutes before the hour and the hour's completed
minutes (a growing 240 + t history). It outputs the log variance of each remaining exposed move t..58. The 60th
action (forced completion) needs no forecast.

Encoders (the Stage 4 GRU's inputs: scaled return, scaled log squared return, standardized log volume, trade
imbalance and time of day):
- minute tokens: one token per minute, causal attention, positions counted from the start of the window. One
  masked pass per hour gives every decision's state; this equals encoding each prefix separately (tested).
- five-minute patches: re-encoded at every decision. The newest patch ends at the last completed minute and only
  the oldest 0-4 bars are dropped. Attention runs over the (all completed) patches; positions count back from the
  newest patch; batch padding is masked.
Heads, from the same encoded state h:
- rollout: s_0 = W h; log var_k = D([s_k, clock_k]); s_{k+1} = s_k + MLP([s_k, clock_k]) (the Stage 4 GRU's head);
  the state advances using only its previous state and known clock features;
- direct: log var_k = MLP([h, clock_k, horizon_k]) for each remaining minute (two hidden layers, nonlinear).
Neither head sees future returns, volume or trades.
"""

import copy
import math
import time

import numpy as np
import torch
from torch import nn

from vol_world_model import CONTEXT, N_INPUTS, N_TOD, VolWorldModel, tod_features
from volatility import EXPOSED

D_MODEL = 32
HEADS = 2
LAYERS = 2
FF = 64
PATCH = 5
LATENT = 16
WIDTH = 32
KINDS = ("gru", "patch_direct", "patch_rollout", "minute_direct", "minute_rollout")


def sinusoid(positions: torch.Tensor, d: int = D_MODEL) -> torch.Tensor:
    """(L,) positions -> (L, d) fixed sinusoidal embedding (no parameters)."""
    i = torch.arange(d // 2, dtype=torch.float32)
    angle = positions.float()[:, None] * torch.exp(-math.log(10000.0) * 2.0 * i / d)[None, :]
    return torch.cat([torch.sin(angle), torch.cos(angle)], dim=-1)


class Encoder(nn.Module):
    def __init__(self, mode: str, n_inputs: int = N_INPUTS):
        super().__init__()
        self.mode = mode
        self.proj = nn.Linear(n_inputs * (PATCH if mode == "patch" else 1), D_MODEL)
        layer = nn.TransformerEncoderLayer(D_MODEL, HEADS, FF, dropout=0.0, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, LAYERS, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(D_MODEL)

    def forward(self, tokens: torch.Tensor, positions: torch.Tensor, pad: torch.Tensor | None = None,
                causal: bool = False) -> torch.Tensor:
        length = tokens.shape[1]
        mask = torch.triu(torch.ones(length, length, dtype=torch.bool), diagonal=1) if causal else None
        x = self.proj(tokens) + sinusoid(positions)[None]
        return self.norm(self.body(x, mask=mask, src_key_padding_mask=pad))


def horizon_features(steps: int) -> torch.Tensor:
    k = torch.arange(steps, dtype=torch.float32)
    return torch.stack([k / EXPOSED, torch.log1p(k) / math.log(EXPOSED + 1.0)], dim=-1)


class RolloutHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_latent = nn.Linear(D_MODEL, LATENT)
        self.transition = nn.Sequential(nn.Linear(LATENT + N_TOD, WIDTH), nn.Tanh(), nn.Linear(WIDTH, LATENT))
        self.decoder = nn.Linear(LATENT + N_TOD, 1)

    @property
    def out_bias(self):
        return self.decoder.bias

    def forward(self, h: torch.Tensor, tod: torch.Tensor) -> torch.Tensor:
        s, out = self.to_latent(h), []
        for k in range(tod.shape[1]):
            z = torch.cat([s, tod[:, k]], dim=-1)
            out.append(self.decoder(z)[:, 0])
            s = s + self.transition(z)
        return torch.stack(out, dim=1) if out else h.new_zeros(h.shape[0], 0)


class DirectHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(D_MODEL + N_TOD + 2, WIDTH), nn.Tanh(), nn.Linear(WIDTH, LATENT), nn.Tanh(),
                                 nn.Linear(LATENT, 1))

    @property
    def out_bias(self):
        return self.net[-1].bias

    def forward(self, h: torch.Tensor, tod: torch.Tensor) -> torch.Tensor:
        b, s = tod.shape[:2]
        z = torch.cat([h[:, None, :].expand(b, s, h.shape[-1]), tod, horizon_features(s)[None].expand(b, s, 2)], -1)
        return self.net(z)[..., 0]


class TransformerVol(nn.Module):
    def __init__(self, mode: str, head: str, seed: int):
        super().__init__()
        torch.manual_seed(seed)  # matched initial encoder weights for the direct and rollout twins of a seed
        self.encoder = Encoder(mode)
        torch.manual_seed(seed + 1)
        self.head = RolloutHead() if head == "rollout" else DirectHead()
        self.mode = mode


def build(kind: str, seed: int) -> nn.Module:
    if kind == "gru":
        torch.manual_seed(seed)
        return VolWorldModel()
    mode, head = kind.split("_")
    return TransformerVol(mode, head, seed)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------- encoded states

def patch_tokens(inputs: np.ndarray, end: np.ndarray, t: np.ndarray):
    """Patches for decisions whose last completed minute is end - 1, with 240 + t minutes of history.

    Keeps the newest 48 + t // 5 full patches (the newest ends at end - 1; the oldest t % 5 bars are dropped).
    Returns tokens (B, P_max, 5 * F) right-aligned, the padding mask (B, P_max) and the patch counts.
    """
    counts = (CONTEXT + t) // PATCH
    p_max = int(counts.max())
    slot = np.arange(p_max)
    first = end[:, None] - PATCH * (p_max - slot)[None, :]  # first minute of each slot, newest slot last
    idx = first[:, :, None] + np.arange(PATCH)[None, None, :]
    tokens = inputs[idx].reshape(len(end), p_max, -1)
    pad = slot[None, :] < (p_max - counts)[:, None]
    return torch.from_numpy(tokens), torch.from_numpy(pad), counts


def states(model: nn.Module, kind: str, inputs: np.ndarray, p0: np.ndarray, times: np.ndarray) -> torch.Tensor:
    """Encoded state at each decision time: (B, T, d). Uses minutes before p0 + t only."""
    if kind == "gru":
        window = torch.from_numpy(inputs[p0[:, None] + np.arange(-CONTEXT, EXPOSED - 1)])
        out, _ = model.encoder(window)
        return out[:, CONTEXT - 1 + torch.as_tensor(times)]
    if model.mode == "minute":
        length = CONTEXT + int(times.max())
        window = torch.from_numpy(inputs[p0[:, None] + np.arange(-CONTEXT, length - CONTEXT)])
        out = model.encoder(window, torch.arange(length), causal=True)
        return out[:, CONTEXT - 1 + torch.as_tensor(times)]
    b, n_t = len(p0), len(times)
    t_all = np.tile(times, b)
    end = np.repeat(p0, n_t) + t_all
    tokens, pad, _ = patch_tokens(inputs, end, t_all)
    positions = torch.arange(tokens.shape[1] - 1, -1, -1)  # distance back from the newest patch
    out = model.encoder(tokens, positions, pad=pad)
    return out[:, -1].reshape(b, n_t, -1)


def head_logvar(model: nn.Module, kind: str, h: torch.Tensor, tod: torch.Tensor) -> torch.Tensor:
    if kind == "gru":
        return model.rollout(h, tod)
    return model.head(h, tod)


def hour_logvar(model, kind, inputs, tod_all, p0, times):
    """Log variance of exposed moves t..58 from each decision time: (B, T, S) with S = 59 - min(times), and the
    validity mask of offsets below 59."""
    h = states(model, kind, inputs, p0, times)
    steps = EXPOSED - int(times.min())
    offset = times[None, :, None] + np.arange(steps)[None, None, :]
    valid = torch.from_numpy(offset < EXPOSED)
    minute = p0[:, None, None] + np.minimum(offset, EXPOSED - 1)
    tod = torch.from_numpy(tod_all[minute])
    b, n_t = len(p0), len(times)
    logvar = head_logvar(model, kind, h.reshape(b * n_t, -1), tod.reshape(b * n_t, steps, N_TOD))
    return logvar.reshape(b, n_t, steps), valid, minute


def nll(model, kind, inputs, tod_all, r, p0, times) -> torch.Tensor:
    logvar, valid, minute = hour_logvar(model, kind, inputs, tod_all, p0, times)
    r2 = torch.from_numpy((r[minute] ** 2).astype(np.float32))
    loss = 0.5 * (logvar + r2 * torch.exp(-logvar))
    return loss[valid.expand(len(p0), -1, -1)].mean()


# ---------------------------------------------------------------- training

def train(kind: str, seed: int, market, inputs: np.ndarray, fit_p0: np.ndarray, stop_panel: np.ndarray, cfg: dict):
    """Adam on fit hours with gradient clipping; early stopping on the shared stop panel at decisions 0/15/30/45.

    The example draws depend only on the seed, so twins of a seed see identical sampled examples.
    """
    model = build(kind, seed)
    head_bias = model.decoder.bias if kind == "gru" else model.head.out_bias
    with torch.no_grad():
        head_bias.fill_(float(np.log(np.mean(market.r[fit_p0[:, None] + np.arange(EXPOSED)] ** 2))))
    rng = np.random.default_rng(seed)
    tod_all = tod_features(market.minute_of_day)
    c = cfg["gru"] if kind == "gru" else cfg["transformer"]
    optimizer = torch.optim.Adam(model.parameters(), lr=c["lr"])
    eval_times = np.array([0, 15, 30, 45])

    def stop_loss():
        with torch.no_grad():
            parts = [(nll(model, kind, inputs, tod_all, market.r, chunk, eval_times).item(), len(chunk))
                     for chunk in np.array_split(stop_panel, max(1, len(stop_panel) // c["eval_chunk"]))]
        return sum(v * n for v, n in parts) / sum(n for _, n in parts)

    start = time.time()
    best, best_state, since_best, step, curve = float("inf"), copy.deepcopy(model.state_dict()), 0, 0, []
    while step < c["max_steps"] and since_best < c["patience"] and time.time() - start < c["max_seconds"]:
        p0 = rng.choice(fit_p0, size=c["batch_hours"], replace=False)
        times = np.sort(rng.choice(EXPOSED, size=c["times_per_hour"], replace=False))
        loss = nll(model, kind, inputs, tod_all, market.r, p0, times)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), c["clip"])
        optimizer.step()
        step += 1
        if step % c["eval_every"] == 0:
            current = stop_loss()
            curve.append((step, current, time.time() - start))
            if np.isfinite(current) and current < best - 1e-5:
                best, best_state, since_best = current, copy.deepcopy(model.state_dict()), 0
            else:
                since_best += 1
    model.load_state_dict(best_state)
    model.eval()
    stopped = ("update cap" if step >= c["max_steps"] else "patience" if since_best >= c["patience"] else "time cap")
    return model, {"kind": kind, "seed": seed, "steps": step, "stop_nll": best, "parameters": parameter_count(model),
                   "seconds": time.time() - start, "curve": curve, "stopped_by": stopped}


# ---------------------------------------------------------------- forecasting for the planner

class CachedForecaster:
    """Pre-computes every decision's variance vector; forecast(t) returns moves t..58 for each hour."""

    def __init__(self, model, kind: str, inputs: np.ndarray, chunk_hours: int = 32):
        self.model, self.kind, self.inputs, self.chunk = model, kind, inputs, chunk_hours
        self.seconds = 0.0

    def prepare(self, market, p0):
        tod_all = tod_features(market.minute_of_day)
        times = np.arange(EXPOSED)
        out = np.empty((len(p0), EXPOSED, EXPOSED), dtype=np.float32)
        start = time.time()
        with torch.no_grad():
            for i in range(0, len(p0), self.chunk):
                lv, _, _ = hour_logvar(self.model, self.kind, self.inputs, tod_all, p0[i:i + self.chunk], times)
                out[i:i + self.chunk] = torch.exp(lv).numpy()
        self.seconds += time.time() - start
        self.var = out

    def forecast(self, t):
        return self.var[:, t, :EXPOSED - t].astype(np.float64)
