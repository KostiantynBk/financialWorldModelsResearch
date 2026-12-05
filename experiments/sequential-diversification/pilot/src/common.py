"""Shared encoding, prespecified seed streams and a small numpy MLP/Adam.
Contains no law parameters."""
import numpy as np

N_PERIODS, N_WARM, N_DEC = 7, 4, 3
FEAT_DIM, WM_DIM = 26, 28
ROOT_TRAIN, ROOT_VAL, ROOT_FIT = 2026120211, 2026120222, 2026120233
N_TRAIN = N_VAL = 256
STREAMS = dict(actor_init=0, critic_init=1, wm_init=2, wm_batch=3, tape_idx=4,
               action=5, branch=6, d_init=7, d_batch=8)


def stream(s, name):
    """Fresh generator for init index s and a named stream (PROTOCOL §2)."""
    return np.random.default_rng(np.random.SeedSequence(ROOT_FIT, spawn_key=(int(s), STREAMS[name])))


# ---------------------------------------------------------------- encoding
def mask_prefix(events, n_obs):
    """events (n,7) full codes -> prefix with slots >= n_obs set to -1. n_obs int or (n,)."""
    ev = np.array(events, dtype=np.int64, copy=True)
    n_obs = np.broadcast_to(np.asarray(n_obs), (len(ev),))
    cols = np.arange(N_PERIODS)[None, :]
    ev[cols >= n_obs[:, None]] = -1
    return ev


def slot_features(prefix):
    prefix = np.asarray(prefix, dtype=np.int64)
    obs = prefix >= 0
    safe = np.where(obs, prefix, 0)
    sign = np.where(obs, np.where(safe & 1, 1.0, -1.0), 0.0)
    cush = np.where(obs, np.where((safe >> 1) & 1, -1.0, 1.0), 0.0)
    return np.stack([obs.astype(float), sign, cush], axis=2).reshape(len(prefix), 3 * N_PERIODS)


def features(prefix, books, d):
    """Actor/critic/D input (n,26). prefix (n,7) with -1 unobserved; books (n,3); d in 1..3."""
    books = np.asarray(books, dtype=float)
    n = len(books)
    d = np.broadcast_to(np.asarray(d), (n,))
    sat = books[:, 1] + books[:, 2]
    oh = np.zeros((n, N_DEC))
    oh[np.arange(n), d - 1] = 1.0
    return np.concatenate([slot_features(prefix),
                           np.log(books[:, 0] / sat)[:, None],
                           (books[:, 1] / sat - 0.5)[:, None], oh], axis=1)


def wm_features(prefix, t):
    """World-model input (n,28): prefix slots (periods < t observed) + one-hot target period t in 1..7."""
    prefix = np.asarray(prefix, dtype=np.int64)
    n = len(prefix)
    t = np.broadcast_to(np.asarray(t), (n,))
    oh = np.zeros((n, N_PERIODS))
    oh[np.arange(n), t - 1] = 1.0
    return np.concatenate([slot_features(prefix), oh], axis=1)


def warmup_index(events4):
    e = np.asarray(events4, dtype=np.int64)
    return e[..., 0] * 64 + e[..., 1] * 16 + e[..., 2] * 4 + e[..., 3]


def warmup_events(w):
    return [(w >> 6) & 3, (w >> 4) & 3, (w >> 2) & 3, w & 3]


# ---------------------------------------------------------------- numpy MLP
class MLP:
    """tanh hidden layers, linear output. params = [W0,b0,W1,b1,...]."""

    def __init__(self, sizes, rng=None, zero_last=True, params=None):
        self.sizes = list(sizes)
        if params is not None:
            self.params = [np.array(p, dtype=float) for p in params]
            return
        self.params = []
        L = len(sizes) - 1
        for i in range(L):
            fi, fo = sizes[i], sizes[i + 1]
            if i == L - 1 and zero_last:
                W = np.zeros((fi, fo))
            else:
                lim = np.sqrt(6.0 / (fi + fo))
                W = rng.uniform(-lim, lim, size=(fi, fo))
            self.params += [W, np.zeros(fo)]

    def n_params(self):
        return int(sum(p.size for p in self.params))

    def forward(self, X):
        acts = [np.asarray(X, dtype=float)]
        h = acts[0]
        L = len(self.params) // 2
        for i in range(L):
            z = h @ self.params[2 * i] + self.params[2 * i + 1]
            h = np.tanh(z) if i < L - 1 else z
            acts.append(h)
        return h, acts

    def __call__(self, X):
        return self.forward(X)[0]

    def backward(self, acts, dout):
        L = len(self.params) // 2
        grads = [None] * len(self.params)
        g = dout
        for i in reversed(range(L)):
            grads[2 * i] = acts[i].T @ g
            grads[2 * i + 1] = g.sum(axis=0)
            if i > 0:
                g = (g @ self.params[2 * i].T) * (1.0 - acts[i] ** 2)
        return grads

    def to_npz_dict(self, prefix=""):
        return {f"{prefix}p{i}": p for i, p in enumerate(self.params)}

    @staticmethod
    def from_npz(z, sizes, prefix=""):
        n = 2 * (len(sizes) - 1)
        return MLP(sizes, params=[z[f"{prefix}p{i}"] for i in range(n)])


class Adam:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, clip=5.0):
        self.params, self.lr, self.b1, self.b2, self.eps, self.clip = params, lr, b1, b2, eps, clip
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads):
        for g in grads:
            if not np.all(np.isfinite(g)):
                raise FloatingPointError("non-finite gradient; abort (PROTOCOL §9)")
        if self.clip is not None:
            norm = np.sqrt(sum(float((g * g).sum()) for g in grads))
            if norm > self.clip:
                grads = [g * (self.clip / norm) for g in grads]
        self.t += 1
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            p -= self.lr * (m / c1) / (np.sqrt(v / c2) + self.eps)


def masked_softmax(logits, mask):
    z = np.where(mask, logits, -np.inf)
    z = z - z.max(axis=1, keepdims=True)
    e = np.where(mask, np.exp(z), 0.0)
    return e / e.sum(axis=1, keepdims=True)


ACTOR_SIZES = (FEAT_DIM, 32, 32, 6)
CRITIC_SIZES = (FEAT_DIM, 32, 32, 1)
D_SIZES = (FEAT_DIM, 32, 32, 12)  # 6 actions x 2 continuations (HOLD, C1); col = c*6 + a
WM_SIZES = (WM_DIM, 64, 64, 4)
