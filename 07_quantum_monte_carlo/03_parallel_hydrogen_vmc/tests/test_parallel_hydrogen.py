"""Test the physics, chain scheduling and the learner's reference checks."""

from dataclasses import replace
from types import ModuleType

import check_learner
import numpy as np
import parallel_hydrogen_numpy_solution as nv
import parallel_hydrogen_torch_solution as tv
import pytest
import torch
from hydrogen_statistics import block_estimate
from parallel_hydrogen_mpi import assigned_ids
from parallel_vmc import Run, combine, summarize


@pytest.mark.parametrize(("module", "backend"), [(nv, "numpy"), (tv, "torch")])
def test_chapter_two_chain_agreement(module: ModuleType, backend: str) -> None:
    check_learner.verify(module, backend)


def test_learner_check_detects_bad_radius(monkeypatch: pytest.MonkeyPatch) -> None:
    original = tv.run_chains
    monkeypatch.setattr(
        tv,
        "run_chains",
        lambda run: [replace(c, radius=(0.0,) * len(c.radius)) for c in original(run)],
    )
    with pytest.raises(AssertionError):
        check_learner.verify(tv, "torch")


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("alpha", [0.7, 1.0, 1.3])
def test_analytic_observables(backend: str, alpha: float) -> None:
    run = Run(alpha=alpha)
    chains = tv.run_chains(run) if backend == "torch" else nv.run_chains(run)
    result = combine(run, chains)
    assert 0.1 < result.acceptance < 0.9
    assert abs(result.radius - 1.5 / alpha) < 6 * result.radius_se
    if alpha == 1:
        assert result.energy == -0.5
        assert result.energy_se == 0
        assert result.energy_ess is None
    else:
        assert abs(result.energy - (alpha**2 / 2 - alpha)) < 6 * result.energy_se
        assert result.energy_ess is not None
        assert result.energy_ess > 0


def test_torch_generators_preserve_global_state() -> None:
    run = Run(chains=2, samples=64, block=4, warmup=0)
    state = torch.random.get_rng_state().clone()
    assert tv.run_chains(run) == tv.run_chains(run)
    assert torch.equal(state, torch.random.get_rng_state())


def test_process_counts_and_chain_order() -> None:
    run = Run(samples=128, block=8, warmup=16)
    serial = nv.run_chains(run)
    for workers in (2, 4):
        assert nv.run_chains(run, workers) == serial
    assert combine(run, serial[::-1]) == combine(run, serial)


def test_seeds_are_stable_and_distinct() -> None:
    run = Run()
    assert run.seeds == (355231105, 3394225019, 2520480020, 1846748587)
    assert replace(run, chains=2).seeds == run.seeds[:2]
    assert set(run.seeds).isdisjoint(replace(run, root_seed=43).seeds)
    with pytest.raises(ValueError, match="chain ID"):
        run.chain_seed(-1)


def test_missing_duplicate_and_corrupt_summaries() -> None:
    run = Run(samples=64, block=4, warmup=0)
    chains = nv.run_chains(run)
    with pytest.raises(ValueError, match="exactly once"):
        combine(run, chains[1:])
    with pytest.raises(ValueError, match="exactly once"):
        combine(run, [chains[1], *chains[1:]])
    with pytest.raises(ValueError, match="seed"):
        combine(run, [replace(chains[0], seed=chains[1].seed), *chains[1:]])
    with pytest.raises(ValueError, match="block"):
        combine(run, [replace(chains[0], energy=()), *chains[1:]])


def test_pooled_variance_includes_between_chain_term() -> None:
    run = Run(chains=2, samples=32, block=2)
    x = np.arange(64, dtype=np.float64).reshape(2, 32)
    chains = [
        summarize(run, i, seed, x[i], x[i] + 1, 0.25 + 0.5 * i)
        for i, seed in enumerate(run.seeds)
    ]
    expected = block_estimate(x.ravel(), 2)
    actual = combine(run, chains)
    assert actual.energy == expected.mean
    assert actual.energy_se == pytest.approx(expected.stderr)
    assert actual.radius == expected.mean + 1
    assert actual.radius_se == pytest.approx(expected.stderr)
    assert actual.energy_ess == pytest.approx(expected.effective_samples)
    assert actual.acceptance == 0.5


@pytest.mark.parametrize("size", [1, 2, 3, 4])
def test_rank_partition(size: int) -> None:
    run = Run()
    groups = [assigned_ids(run, rank, size) for rank in range(size)]
    assert sorted(i for group in groups for i in group) == list(range(run.chains))


@pytest.mark.parametrize("workers", [0, 5])
def test_invalid_worker_count(workers: int) -> None:
    with pytest.raises(ValueError, match="workers"):
        nv.run_chains(Run(), workers)
    with pytest.raises(ValueError, match="rank"):
        assigned_ids(Run(), 0, workers)


def test_validation() -> None:
    with pytest.raises(ValueError, match="alpha"):
        Run(alpha=float("nan"))
    with pytest.raises(ValueError, match="width"):
        Run(width=0)
    with pytest.raises(ValueError, match="root_seed"):
        Run(root_seed=-1)
    with pytest.raises(ValueError, match="warmup"):
        Run(warmup=-1)
    with pytest.raises(ValueError, match="chains"):
        Run(chains=0)
    with pytest.raises(ValueError, match="complete"):
        Run(samples=4097)
    with pytest.raises(ValueError, match="complete"):
        Run(samples=256)
    with pytest.raises(ValueError, match="block"):
        Run(block=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_batch() -> None:
    run = Run()
    result = combine(run, tv.run_chains(run, device="cuda"))
    assert abs(result.energy + 0.455) < 6 * result.energy_se
    assert abs(result.radius - 1.5 / run.alpha) < 6 * result.radius_se
