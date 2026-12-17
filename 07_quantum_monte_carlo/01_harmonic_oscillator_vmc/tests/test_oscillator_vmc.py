"""Exact physics, probability moments, and uncertainty regression checks."""

import numpy as np
import oscillator_vmc_numpy_solution as nv
import oscillator_vmc_torch_solution as tv
import pytest
import torch
from vmc_statistics import block_estimate, exact_energy, exact_variance


@pytest.mark.parametrize("alpha", [0.5, 0.8, 1.0, 1.5, 2.0])
def test_local_energy_by_gaussian_derivatives(alpha: float) -> None:
    x = torch.linspace(-3, 3, 31, dtype=torch.float64, requires_grad=True)
    psi = torch.exp(-alpha * x.square() / 2)
    first = torch.autograd.grad(psi.sum(), x, create_graph=True)[0]
    second = torch.autograd.grad(first.sum(), x)[0]
    expected = (-second / 2 + x.square() * psi / 2) / psi
    torch.testing.assert_close(tv.local_energy(x, alpha), expected)
    np.testing.assert_allclose(
        nv.local_energy(x.detach().numpy(), alpha),
        expected.detach().numpy(),
        atol=1e-14,
    )
    assert exact_energy(alpha) >= 0.5


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("alpha", [0.5, 2.0])
def test_sample_distribution(backend: str, alpha: float) -> None:
    if backend == "numpy":
        x, acceptance = nv.sample(alpha, num_samples=32768, seed=71)
    else:
        tensor, acceptance = tv.sample(alpha, num_samples=32768, seed=71)
        assert tensor.dtype == torch.float64
        x = tensor.numpy()
    assert 0.1 < acceptance < 0.9
    assert np.any(np.diff(x) == 0)  # Rejected moves must remain in the history.
    for values, exact in (
        (x, 0.0),
        (x**2, 1 / (2 * alpha)),
        (x**4, 3 / (4 * alpha**2)),
        (nv.local_energy(x, alpha), exact_energy(alpha)),
    ):
        result = block_estimate(values, 256)
        assert abs(result.mean - exact) < 5 * result.stderr
    variance = float(np.var(nv.local_energy(x, alpha)))
    assert variance == pytest.approx(exact_variance(alpha), rel=0.18)


def test_zero_variance_is_not_sampler_validation() -> None:
    energy = nv.local_energy(np.full(4096, 100.0), 1.0)
    result = block_estimate(energy, 128)
    assert result.mean == 0.5
    assert result.stderr == 0
    assert result.effective_samples is None


def test_block_error_detects_repeated_observations() -> None:
    independent = np.random.default_rng(7).normal(size=1024)
    repeated = np.repeat(independent, 32)
    result = block_estimate(repeated, 32)
    expected = float(np.std(independent, ddof=1) / np.sqrt(independent.size))
    assert result.stderr == pytest.approx(expected)
    assert result.stderr > 5 * result.naive_stderr


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_local_seed_reproducibility(backend: str) -> None:
    if backend == "numpy":
        a, rate_a = nv.sample(0.8, num_samples=64, warmup=8, seed=9)
        b, rate_b = nv.sample(0.8, num_samples=64, warmup=8, seed=9)
        np.testing.assert_array_equal(a, b)
    else:
        state = torch.random.get_rng_state().clone()
        a_t, rate_a = tv.sample(0.8, num_samples=64, warmup=8, seed=9)
        b_t, rate_b = tv.sample(0.8, num_samples=64, warmup=8, seed=9)
        torch.testing.assert_close(a_t, b_t, rtol=0, atol=0)
        torch.testing.assert_close(state, torch.random.get_rng_state())
    assert rate_a == rate_b


@pytest.mark.parametrize("alpha", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_alpha(alpha: float) -> None:
    with pytest.raises(ValueError, match="alpha"):
        nv.sample(alpha)
    with pytest.raises(ValueError, match="alpha"):
        tv.sample(alpha)


def test_invalid_controls() -> None:
    for sampler in (nv.sample, tv.sample):
        with pytest.raises(ValueError, match="proposal_width"):
            sampler(1.0, proposal_width=0)
        with pytest.raises(ValueError, match="warmup"):
            sampler(1.0, warmup=-1)
        with pytest.raises(ValueError, match="num_samples"):
            sampler(1.0, num_samples=1)
        with pytest.raises(ValueError, match="initial_x"):
            sampler(1.0, initial_x=float("nan"))
    with pytest.raises(ValueError, match="complete blocks"):
        block_estimate(np.ones(100), 32)
    with pytest.raises(ValueError, match="one-dimensional"):
        block_estimate(np.ones((32, 2)), 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_sampling() -> None:
    x, rate = tv.sample(0.5, num_samples=256, warmup=32, device="cuda")
    assert x.device.type == "cuda"
    assert torch.isfinite(x).all()
    assert 0 < rate < 1
