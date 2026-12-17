"""Exact Coulomb physics and statistical checks of Cartesian sampling."""

import hydrogen_vmc_numpy_solution as nv
import hydrogen_vmc_torch_solution as tv
import numpy as np
import pytest
import torch
from hydrogen_statistics import block_estimate, exact_energy, exact_variance
from scipy.integrate import quad


@pytest.mark.parametrize("alpha", [0.7, 1.0, 1.3])
def test_cartesian_laplacian(alpha: float) -> None:
    x = torch.tensor(
        [[0.1, 0.2, 0.3], [1.0, -2.0, 0.5]], dtype=torch.float64, requires_grad=True
    )
    r = torch.linalg.vector_norm(x, dim=1)
    psi = torch.exp(-alpha * r)
    gradient = torch.autograd.grad(psi.sum(), x, create_graph=True)[0]
    laplacian = torch.zeros_like(r)
    for axis in range(3):
        second = torch.autograd.grad(gradient[:, axis].sum(), x, retain_graph=True)[0]
        laplacian += second[:, axis]
    expected = -laplacian / (2 * psi) - 1 / r
    torch.testing.assert_close(tv.local_energy(x, alpha), expected)
    np.testing.assert_allclose(
        nv.local_energy(x.detach().numpy(), alpha),
        expected.detach().numpy(),
        atol=1e-14,
    )


@pytest.mark.parametrize("alpha", [0.7, 1.0, 1.3])
def test_radial_quadrature(alpha: float) -> None:
    def density(r: float) -> float:
        return float(4 * alpha**3 * r**2 * np.exp(-2 * alpha * r))

    energy = quad(
        lambda r: density(r) * (-(alpha**2) / 2 + (alpha - 1) / r), 0, np.inf
    )[0]
    variance = quad(
        lambda r: (
            density(r) * (-(alpha**2) / 2 + (alpha - 1) / r - exact_energy(alpha)) ** 2
        ),
        0,
        np.inf,
    )[0]
    assert quad(density, 0, np.inf)[0] == pytest.approx(1.0)
    assert energy == pytest.approx(exact_energy(alpha), abs=1e-10)
    assert variance == pytest.approx(exact_variance(alpha), abs=1e-10)
    assert quad(lambda r: density(r) / r**2, 0, np.inf)[0] == pytest.approx(
        2 * alpha**2
    )
    assert exact_energy(alpha) >= -0.5


@pytest.mark.parametrize("backend", ["numpy", "torch", "direct"])
@pytest.mark.parametrize("alpha", [0.7, 1.3])
def test_radial_and_angular_distribution(backend: str, alpha: float) -> None:
    block = 256
    if backend == "numpy":
        x, rate = nv.sample(alpha, num_samples=32768, seed=71)
    elif backend == "torch":
        tensor, rate = tv.sample(alpha, num_samples=32768, seed=71)
        assert tensor.dtype == torch.float64
        x = tensor.numpy()
    else:
        x = nv.direct_sample(alpha, 32768, seed=71)
        rate = 1.0
        block = 1
    if backend != "direct":
        assert 0.1 < rate < 0.9
        assert np.any(np.all(np.diff(x, axis=0) == 0, axis=1))
    r = nv.radii(x)
    for values, expected in (
        (r, 3 / (2 * alpha)),
        (r**2, 3 / alpha**2),
        (1 / r, alpha),
        (nv.local_energy(x, alpha), exact_energy(alpha)),
        (x[:, 0] / r, 0.0),
        ((x[:, 2] / r) ** 2, 1 / 3),
    ):
        result = block_estimate(values, block)
        assert abs(result.mean - expected) < 6 * result.stderr


def test_cusp_and_origin() -> None:
    origin = np.zeros((1, 3), dtype=np.float64)
    assert nv.local_energy(origin, 1.0)[0] == -0.5
    assert tv.local_energy(torch.from_numpy(origin), 1.0).item() == -0.5
    for alpha in (0.7, 1.3):
        with pytest.raises(ValueError, match="origin"):
            nv.local_energy(origin, alpha)
        with pytest.raises(ValueError, match="origin"):
            tv.local_energy(torch.from_numpy(origin), alpha)
    near = np.array([[1e-9, 0, 0]], dtype=np.float64)
    assert nv.local_energy(near, 0.7)[0] < -1e8
    assert nv.local_energy(near, 1.3)[0] > 1e8
    assert nv.local_energy(near, 1.0)[0] == -0.5


def test_zero_energy_variance_does_not_check_density() -> None:
    wrong_positions = np.full((4096, 3), 100.0)
    result = block_estimate(nv.local_energy(wrong_positions, 1.0), 128)
    assert result.mean == -0.5
    assert result.stderr == 0
    assert result.effective_samples is None


def test_block_error_identity() -> None:
    independent = np.random.default_rng(9).normal(size=1024)
    result = block_estimate(np.repeat(independent, 32), 32)
    assert result.stderr == pytest.approx(np.std(independent, ddof=1) / 32)
    assert result.stderr > 5 * result.naive_stderr


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_reproducibility(backend: str) -> None:
    if backend == "numpy":
        a, ra = nv.sample(0.7, num_samples=64, warmup=16)
        b, rb = nv.sample(0.7, num_samples=64, warmup=16)
        np.testing.assert_array_equal(a, b)
    else:
        state = torch.random.get_rng_state().clone()
        at, ra = tv.sample(0.7, num_samples=64, warmup=16)
        bt, rb = tv.sample(0.7, num_samples=64, warmup=16)
        torch.testing.assert_close(at, bt, atol=0, rtol=0)
        torch.testing.assert_close(state, torch.random.get_rng_state())
    assert ra == rb


@pytest.mark.parametrize("alpha", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_alpha(alpha: float) -> None:
    for sampler in (nv.sample, tv.sample):
        with pytest.raises(ValueError, match="alpha"):
            sampler(alpha)


def test_invalid_controls_and_shapes() -> None:
    for sampler in (nv.sample, tv.sample):
        with pytest.raises(ValueError, match="initial_position"):
            sampler(0.7, initial_position=(0, 0, 0))
        with pytest.raises(ValueError, match="proposal_width"):
            sampler(0.7, proposal_width=0)
        with pytest.raises(ValueError, match="warmup"):
            sampler(0.7, warmup=-1)
        with pytest.raises(ValueError, match="num_samples"):
            sampler(0.7, num_samples=1)
    with pytest.raises(ValueError, match="shape"):
        nv.local_energy(np.ones(3), 0.7)
    with pytest.raises(ValueError, match="shape"):
        tv.local_energy(torch.ones(3), 0.7)
    with pytest.raises(ValueError, match="finite"):
        nv.local_energy(np.full((2, 3), np.nan), 0.7)
    with pytest.raises(ValueError, match="complete blocks"):
        block_estimate(np.ones(100), 32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_sampling() -> None:
    x, rate = tv.sample(0.7, num_samples=256, warmup=32, device="cuda")
    assert x.device.type == "cuda"
    assert torch.isfinite(tv.local_energy(x, 0.7)).all()
    assert 0 < rate < 1
