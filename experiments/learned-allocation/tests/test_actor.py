import torch

from learned_allocation.actor import Actor, build_actor, param_hash
from learned_allocation.features import windows_at


def _inputs(B=3, L=5, N=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(B, L, N, 2, generator=g, dtype=torch.float64) * 0.01
    cash = torch.rand(B, generator=g, dtype=torch.float64) * 5000
    vals = torch.rand(B, N, generator=g, dtype=torch.float64) * 2000
    return w, cash, vals


def _rich_actor(seed=0):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        a = Actor(lookback=5, hidden=16)
        for p in a.parameters():
            torch.nn.init.normal_(p, std=0.5)
    return a


def test_output_on_closed_simplex_and_full_support_at_init():
    a = build_actor(0)
    p = a(*_inputs())
    assert p.shape == (3, 6)
    assert (p > 0).all()  # near-uniform at initialisation: no prescribed holdings
    assert torch.allclose(p.sum(-1), torch.ones(3, dtype=torch.float64), atol=1e-12)
    assert (p - 1 / 6).abs().max() < 0.01


def test_permutation_equivariance_no_identity():
    a = _rich_actor()
    w, c, v = _inputs(N=6)
    perm = torch.tensor([3, 0, 5, 1, 4, 2])
    p = a(w, c, v)
    q = a(w[:, :, perm], c, v[:, perm])
    assert torch.allclose(q[:, :2], p[:, :2], atol=1e-12)
    assert torch.allclose(q[:, 2:], p[:, 2:][:, perm], atol=1e-12)


def test_same_parameters_any_universe_size():
    a = _rich_actor()
    for n in (1, 3, 9):
        p = a(*_inputs(N=n))
        assert p.shape[-1] == n + 2


def test_book_feeds_back_into_actions():
    a = _rich_actor()
    w, c, v = _inputs()
    v = v.clone().requires_grad_()
    p = a(w, c, v)
    (gv,) = torch.autograd.grad(p[:, 2:].pow(2).sum() + p[:, 0].sum(), v)
    assert gv.abs().sum() > 0
    p2 = a(w, c, v.detach() * torch.tensor([3.0, 0.1, 1.0, 1.0], dtype=torch.float64))
    assert not torch.allclose(p, p2)


def test_exact_cash_and_exact_keep_vertices_reachable():
    a = build_actor(0)
    with torch.no_grad():
        a.book_head[-1].bias[:] = torch.tensor([0.0, 50.0], dtype=torch.float64)
    p = a(*_inputs())
    assert torch.equal(p[:, 1], torch.ones(3, dtype=torch.float64))
    assert (p[:, [0, 2, 3, 4, 5]] == 0).all()
    with torch.no_grad():
        a.book_head[-1].bias[:] = torch.tensor([50.0, 0.0], dtype=torch.float64)
    p = a(*_inputs())
    assert torch.equal(p[:, 0], torch.ones(3, dtype=torch.float64))


def test_full_single_stock_vertex_reachable():
    a = build_actor(0)
    with torch.no_grad():
        a.stock_head.weight.zero_()
        a.stock_head.bias.fill_(0.0)
        a.book_head[-1].bias[:] = torch.tensor([-50.0, -50.0], dtype=torch.float64)
        # a feature-dependent stock logit: make phi output depend on own lag strongly
        a.stock_head.weight.fill_(0.0)
        a.stock_head.weight[0, 0] = 200.0
        a.phi[0].weight.zero_()
        a.phi[0].bias.zero_()
        a.phi[0].weight[0, 0] = 1.0  # first per-stock lag feature
        a.phi[2].weight.zero_()
        a.phi[2].bias.zero_()
        a.phi[2].weight[0, 0] = 1.0
    w, c, v = _inputs(B=1)
    w[0, 0, :, 0] = torch.tensor([0.0, 0.03, 0.0, 0.0], dtype=torch.float64)
    p = a(w, c, v)
    assert p[0].tolist() == [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]


def test_windows_are_strictly_past():
    X = torch.randn(50, 3, 2, dtype=torch.float64)
    k = torch.tensor([10, 20])
    w1 = windows_at(X, k, 5)
    X2 = X.clone()
    X2[10:] = float("nan")  # everything at/after the first decision
    assert torch.equal(windows_at(X2, k[:1], 5), w1[:1])
    assert torch.equal(w1[1], X[15:20])


def test_param_hash_deterministic():
    assert param_hash(build_actor(7)) == param_hash(build_actor(7))
    assert param_hash(build_actor(7)) != param_hash(build_actor(8))
