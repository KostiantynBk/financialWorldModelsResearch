import torch

from learned_allocation.simplex import sparsemax


def test_simplex_kkt_random():
    g = torch.Generator().manual_seed(0)
    for _ in range(200):
        n = int(torch.randint(2, 12, (1,), generator=g))
        z = torch.randn(n, generator=g, dtype=torch.float64) * 2
        p = sparsemax(z)
        assert (p >= 0).all()
        assert abs(float(p.sum()) - 1.0) < 1e-12
        S = p > 0
        tau = (z[S] - p[S]).mean()
        assert torch.allclose(z[S] - p[S], tau.expand(int(S.sum())), atol=1e-12)
        assert (z[~S] <= tau + 1e-12).all()


def test_exact_vertices_and_zeros():
    p = sparsemax(torch.tensor([5.0, 0.0, 0.0, -1.0], dtype=torch.float64))
    assert p.tolist() == [1.0, 0.0, 0.0, 0.0]
    p = sparsemax(torch.tensor([0.3, 0.2, -3.0], dtype=torch.float64))
    assert p[2].item() == 0.0 and p[0] > p[1] > 0


def test_uniform_and_batch_dim():
    z = torch.zeros(3, 7, dtype=torch.float64)
    assert torch.allclose(sparsemax(z, dim=-1), torch.full((3, 7), 1 / 7, dtype=torch.float64))
    assert torch.allclose(sparsemax(z.T, dim=0), torch.full((7, 3), 1 / 7, dtype=torch.float64))


def test_jacobian_matches_theory_and_gradcheck():
    z = torch.tensor([0.9, 0.5, 0.45, -2.0, 0.1], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(sparsemax, (z,))
    J = torch.autograd.functional.jacobian(sparsemax, z)
    S = (sparsemax(z) > 0).double()
    k = S.sum()
    expected = torch.diag(S) - torch.outer(S, S) / k
    assert torch.allclose(J, expected, atol=1e-12)
