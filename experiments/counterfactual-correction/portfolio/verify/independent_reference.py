"""Independent reference for Test B ($10,000 portfolio, next-day error carry). Does not import `tb`.

Adapted for this release from the navigator's audit script. It contains its own generator, price-based
features, ridge refit, budget-multiplier allocator (bisection on the water level), dollar ledger
(fixed-point contraction of the self-financing identity), drawdown and group bootstrap. `compare_run`
checks a `tb` run directory's saved arrays and `results/summary.json` against this reference.

Portable default: the fixture seeds/sizes used by the tests (101-104; 6/4 episodes, 3 groups, 50
draws). The completed study's seeds/sizes require `--archival-official-rerun`, which re-draws the
official synthetic market and is NOT authorized by this release.

    python verify/independent_reference.py --selftest
    python verify/independent_reference.py --run-dir <fixture run directory>
"""
import argparse
import json
import os
import sys

import numpy as np

FEE, CURVE, T, START = 0.001, 0.012, 72, 8
NAMES = ("OFF", "ON", "CAL", "CASH", "EW")
FIXTURE = dict(fit_seed=101, fit_e=6, cal_seed=102, cal_e=4, eval_seed=103, eval_groups=3, boot_seed=104, boot_draws=50)
OFFICIAL = dict(fit_seed=47201, fit_e=192, cal_seed=47202, cal_e=128, eval_seed=47203, eval_groups=256,
                boot_seed=47204, boot_draws=5000)


def interval(d, idx):
    m = d[idx].mean(axis=-1)
    return {"mean": float(d.mean()), "lo90": float(np.percentile(m, 5)), "hi90": float(np.percentile(m, 95))}


def market(seed, num, paired):
    rng = np.random.Generator(np.random.PCG64(seed))
    sh = (num, T, 5)
    g = rng.uniform(-.0015, .0015, sh)
    s = 2 * rng.integers(0, 2, sh) - 1
    keep = rng.random(sh)
    cs = rng.uniform(-np.sqrt(3), np.sqrt(3), (num, T))
    each = rng.uniform(-np.sqrt(3), np.sqrt(3), sh)
    p = s.copy()
    for k in range(1, T):
        p[:, k] = np.where(keep[:, k] < .8, p[:, k - 1], s[:, k])

    def prices(h):
        base = .0004 + .0035 * h + .002 * cs[..., None] + .004 * each
        base[:, 1:] += .0012 * np.sign(g[:, :-1])
        op, cl, q = g.copy(), g.copy(), np.full((num, 5), 100.)
        for k in range(T):
            op[:, k] = q * (1. + g[:, k])
            cl[:, k] = op[:, k] * (1. + base[:, k])
            q = cl[:, k]
        return op, cl

    if paired:  # [group, branch(P,F), t, stock]
        pp, ff = prices(p), prices(s)
        return np.stack([pp[0], ff[0]], axis=1), np.stack([pp[1], ff[1]], axis=1)
    h = np.concatenate([p[:num // 2], s[num // 2:]], axis=0)  # first half persistent
    return prices(h)


def feats(op, cl):
    e, t, s = op.shape
    prev = np.concatenate([np.full_like(cl[:, :1], 100.), cl[:, :-1]], axis=1)
    g, b = op / prev - 1, cl / op - 1
    x = np.full((e, t, s, 4), np.nan)
    x[:, 3:, :, 0] = np.sign(g[:, 2:-1])
    x[:, 3:, :, 1] = b[:, 2:-1]
    x[:, 3:, :, 2] = (b[:, :-3] + b[:, 1:-2] + b[:, 2:-1]) / 3
    x[:, 3:, :, 3] = b[:, 2:-1].mean(2, keepdims=True)
    return x, b


def refit(op, cl):
    """Ridge via augmented least squares (different route from the closed form in `tb.model`)."""
    x, y = feats(op, cl)
    z, y = x[:, 3:].reshape(-1, 4), y[:, 3:].ravel()
    mean, sd, m = z.mean(0), z.std(0), y.mean()
    z = (z - mean) / sd
    coef = np.linalg.lstsq(np.vstack([z, np.sqrt(20) * np.eye(4)]), np.r_[y - m, np.zeros(4)], rcond=None)[0]
    return mean, sd, m, coef


def estimates(op, cl, pars):
    x, y = feats(op, cl)
    m, sd, y0, coef = pars
    base = y0 + ((x - m) / sd) @ coef
    res = np.full_like(y, np.nan)
    res[:, 1:] = y[:, :-1] - base[:, :-1]
    return base, res, y


def target(mu, w0):
    """Soft threshold around the existing weight with a bisected budget multiplier."""
    n = len(mu)
    delta = mu - CURVE * w0

    def at(lam):
        x = delta - lam[:, None]
        return np.maximum(0., w0 + (np.maximum(x - FEE, 0.) + np.minimum(x + FEE, 0.)) / CURVE)

    lo = np.zeros(n)
    uncon = at(lo)
    hi = np.maximum(mu.max(1) + FEE, 0.)
    binding = uncon.sum(1) > 1
    for _ in range(51):
        z = (lo + hi) * .5
        more = at(z).sum(1) > 1
        lo, hi = np.where(more, z, lo), np.where(more, hi, z)
    return np.where(binding[:, None], at((lo + hi) * .5), uncon)


def ledger(op, cl, fore, mode):
    n, t, s = op.shape
    c, shares = np.full(n, 10000.), np.zeros((n, s))
    keys = ("w", "w0", "hold", "fee", "open_pre", "open_post", "close", "cash", "expose", "trade")
    out = {k: [] for k in keys}
    peak, dd = c.copy(), np.zeros(n)
    for k in range(START, T):
        old = shares * cl[:, k - 1]
        vold = c + old.sum(1)
        w0 = old / vold[:, None]
        if mode == "CASH":
            w, hold = w0.copy(), np.ones(n, dtype=bool)
        elif mode == "EW":
            w = np.full_like(w0, .2) if k == START else w0.copy()
            hold = np.full(n, k != START, dtype=bool)
        else:
            w = target(fore[:, k], w0)
            hold = np.max(np.abs(w - w0), axis=-1) <= 1e-12
        h = shares * op[:, k]
        v = c + h.sum(1)
        after = v.copy()
        for _ in range(9):  # contraction of Y = V - fee*sum|w*Y - H| (slope <= 0.001)
            after = v - FEE * np.abs(w * after[:, None] - h).sum(1)
        final = np.where(hold[:, None], h, w * after[:, None])
        shares_new = np.where(hold[:, None], shares, final / op[:, k])
        delta = final - h
        fee = FEE * np.abs(delta).sum(1)
        c = c - delta.sum(1) - fee
        shares = shares_new
        post = c + final.sum(1)
        stock = shares * cl[:, k]
        nav = c + stock.sum(1)
        assert c.min() > -1e-7 and np.all(shares >= -1e-10) and np.max(np.abs(post + fee - v)) < 1e-8
        for mark in (v, post, nav):
            peak = np.maximum(peak, mark)
            dd = np.maximum(dd, 1 - mark / peak)
        for name, arr in (("w", w), ("w0", w0), ("hold", hold), ("fee", fee), ("open_pre", v), ("open_post", post),
                          ("close", nav), ("cash", c), ("expose", stock.sum(1) / nav), ("trade", delta)):
            out[name].append(arr.copy())
    out = {k: np.stack(a, axis=1) for k, a in out.items()}
    out["drawdown"] = dd
    return out


def reference(p) -> dict:
    G = p["eval_groups"]
    fit = market(p["fit_seed"], p["fit_e"], False)
    cal = market(p["cal_seed"], p["cal_e"], False)
    ev_o, ev_c = market(p["eval_seed"], G, True)
    pars = refit(*fit)
    m, e, y = estimates(*cal, pars)
    beta = float(np.sum(e[:, 4:] * (y[:, 4:] - m[:, 4:])) / np.sum(e[:, 4:] ** 2))
    op, cl = ev_o.reshape(2 * G, T, 5), ev_c.reshape(2 * G, T, 5)
    mu, e, y = estimates(op, cl, pars)
    fore = {"OFF": mu, "ON": mu + e, "CAL": mu + beta * e}
    tr = {k: ledger(op, cl, fore.get(k), k) for k in NAMES}
    idx = np.random.Generator(np.random.PCG64(p["boot_seed"])).integers(0, G, (p["boot_draws"], G))
    ending = {k: tr[k]["close"][:, -1].reshape(G, 2) for k in NAMES}
    summary = {}
    for k in NAMES:
        fees = tr[k]["fee"].sum(1).reshape(G, 2)
        mdd = tr[k]["drawdown"].reshape(G, 2)
        summary[k] = {"ending_P": float(ending[k][:, 0].mean()), "ending_F": float(ending[k][:, 1].mean()),
                      "ending_mix": float(ending[k].mean()), "fees_mix": float(fees.mean()), "mdd_mix": float(mdd.mean())}
    on_off = ending["ON"] - ending["OFF"]
    contrasts = {"ON-OFF": {"P": interval(on_off[:, 0], idx), "F": interval(on_off[:, 1], idx),
                            "mix": interval(on_off.mean(1), idx), "P_minus_F": interval(on_off[:, 0] - on_off[:, 1], idx)},
                 "ON-CAL": {"mix": interval((ending["ON"] - ending["CAL"]).mean(1), idx)}}
    dd_delta = float((tr["ON"]["drawdown"] - tr["OFF"]["drawdown"]).mean())
    gates = {"persistent_only": bool(contrasts["ON-OFF"]["P"]["lo90"] > 25 and contrasts["ON-OFF"]["P_minus_F"]["lo90"] > 0),
             "general_pilot": bool(contrasts["ON-OFF"]["mix"]["lo90"] > 25 and contrasts["ON-CAL"]["mix"]["lo90"] > 25
                                   and dd_delta <= .01)}
    return {"beta": beta, "summary": summary, "contrasts": contrasts, "gates": gates, "dd_delta_mix": dd_delta,
            "arrays": {"O": ev_o, "C": ev_c, "forecast": fore, "traces": tr}}


def compare_run(run_dir, p, tol=1e-8) -> dict:
    ref = reference(p)
    G = p["eval_groups"]
    ev = os.path.join(run_dir, "outputs", "eval")
    worst = {}

    def chk(k, a, b, t=tol):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        assert a.shape == b.shape, (k, a.shape, b.shape)
        both = np.isnan(a) & np.isnan(b)
        worst[k] = float(np.max(np.where(both, 0., np.abs(a - b)))) if a.size else 0.
        assert worst[k] < t, (k, worst[k])

    def load(name):
        return np.load(os.path.join(ev, f"{name}.npy"), allow_pickle=False)

    fz = json.load(open(os.path.join(run_dir, "receipts", "fit_freeze.json")))
    chk("cal_beta", ref["beta"], fz["cal_beta"]["beta"], 1e-10)
    for j, br in enumerate(("P", "F")):
        chk(f"{br}_O", load(f"{br}_O"), ref["arrays"]["O"][:, j])
        chk(f"{br}_C", load(f"{br}_C"), ref["arrays"]["C"][:, j])
        for a in ("OFF", "ON", "CAL"):
            mine = ref["arrays"]["forecast"][a].reshape(G, 2, T, 5)[:, j]
            chk(f"{br}_forecast_{a}", load(f"{br}_forecast_{a}")[:, START:], mine[:, START:], 1e-10)
        for a in NAMES:
            tr = ref["arrays"]["traces"][a]
            chk(f"{br}_{a}_nav_close", load(f"{br}_{a}_nav_close"), tr["close"].reshape(G, 2, -1)[:, j], 1e-6)
            chk(f"{br}_{a}_fee", load(f"{br}_{a}_fee"), tr["fee"].reshape(G, 2, -1)[:, j], 1e-8)
            chk(f"{br}_{a}_target", load(f"{br}_{a}_target"), tr["w"].reshape(G, 2, -1, 5)[:, j], 1e-7)
    s = json.load(open(os.path.join(run_dir, "results", "summary.json")))
    for g in ("persistent_only", "general_pilot"):
        assert bool(s["gates"][g]["passed"]) == ref["gates"][g], g
    return {"checks": len(worst), "largest_discrepancy": max(worst.values()), "gates": ref["gates"],
            "ending_mix": {k: v["ending_mix"] for k, v in ref["summary"].items()}}


def selftest() -> str:
    old = np.array([[.2, .1, 0., .3, 0.], [0, 0, 0, 0, 0], [.2] * 5])
    m = np.array([CURVE * old[0], np.zeros(5), np.array([.08, -.08, -.08, -.08, -.08])])
    w = target(m, old)
    assert np.allclose(w[0], old[0]) and np.allclose(w[1], 0) and np.allclose(w[2], [1, 0, 0, 0, 0])
    op = np.full((2, 72, 5), 100.)
    cl = op.copy()
    cl[:, 8:, 0] = 105.
    op[:, 9:, 0] = 105.
    cash, hold = ledger(op, cl, None, "CASH"), ledger(op, cl, None, "EW")
    q = .2e4 / (1.001 * 100)
    assert np.allclose(hold["close"][:, -1], q * (4 * 100 + 105)) and np.allclose(cash["close"], 10000)
    assert (hold["fee"][:, 1:] == 0).all() and np.max(np.abs(hold["open_pre"][:, 0] - 10000)) == 0
    return "allocator no-trade band, water level, exact fees, cash and buy-and-hold fixtures passed"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run-dir")
    ap.add_argument("--archival-official-rerun", action="store_true",
                    help="use the completed study's seeds/sizes (re-draws the official synthetic market; not authorized by default)")
    a = ap.parse_args(argv)
    if a.selftest or not a.run_dir:
        print(selftest())
        return
    p = OFFICIAL if a.archival_official_rerun else FIXTURE
    out = compare_run(a.run_dir, p)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    sys.exit(main())
