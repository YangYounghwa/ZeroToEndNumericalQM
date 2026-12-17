"""Chain identities and block statistics shared by the parallel VMC exercises."""

from dataclasses import dataclass
from math import isfinite, sqrt

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class Run:
    alpha: float = 0.7
    chains: int = 4
    samples: int = 8192
    warmup: int = 1024
    width: float = 1.0
    block: int = 256
    root_seed: int = 42

    def __post_init__(self) -> None:
        for name, value, minimum in (
            ("chains", self.chains, 1),
            ("samples", self.samples, 1),
            ("warmup", self.warmup, 0),
            ("block", self.block, 1),
            ("root_seed", self.root_seed, 0),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        for name, scale in (("alpha", self.alpha), ("width", self.width)):
            if not isfinite(scale) or scale <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if self.samples % self.block or self.samples // self.block < 16:
            raise ValueError("use at least 16 complete blocks per chain")
        if len(set(self.seeds)) != self.chains:
            raise ValueError("duplicate chain seeds. Change the root seed.")

    @property
    def seeds(self) -> tuple[int, ...]:
        """Both backends accept a 32-bit seed. Check for collisions in this run."""
        return tuple(self.chain_seed(i) for i in range(self.chains))

    def chain_seed(self, index: int) -> int:
        if type(index) is not int or not 0 <= index < self.chains:
            raise ValueError("invalid chain ID")
        sequence = np.random.SeedSequence([index, self.root_seed])
        return int(sequence.generate_state(1)[0])


@dataclass(frozen=True)
class Chain:
    index: int
    seed: int
    energy: tuple[float, ...]
    radius: tuple[float, ...]
    energy_m2: float
    acceptance: float


@dataclass(frozen=True)
class Estimate:
    energy: float
    energy_se: float
    radius: float
    radius_se: float
    acceptance: float
    energy_ess: float | None

    def __str__(self) -> str:
        ess = "undefined" if self.energy_ess is None else f"{self.energy_ess:.1f}"
        return (
            f"E = {self.energy:.7f} +/- {self.energy_se:.7f} Ha, "
            f"<r> = {self.radius:.6f} +/- {self.radius_se:.6f} bohr, "
            f"acceptance = {self.acceptance:.3f}, energy ESS = {ess}"
        )


def summarize(
    run: Run,
    index: int,
    seed: int,
    energies: NDArray[np.float64],
    radii: NDArray[np.float64],
    acceptance: float,
) -> Chain:
    """Form consecutive blocks inside one chain before any communication."""
    if energies.shape != (run.samples,) or radii.shape != (run.samples,):
        raise ValueError("expected one scalar per production step")
    if not np.isfinite(energies).all() or not np.isfinite(radii).all():
        raise ValueError("observations must be finite")
    if not 0 <= acceptance <= 1:
        raise ValueError("acceptance must be a fraction")

    def means(values: NDArray[np.float64]) -> tuple[float, ...]:
        return tuple(map(float, values.reshape(-1, run.block).mean(axis=1)))

    return Chain(
        index,
        seed,
        means(energies),
        means(radii),
        float(np.sum((energies - energies.mean()) ** 2)),
        acceptance,
    )


def combine(run: Run, chains: list[Chain]) -> Estimate:
    """Pool equal-length blocks in chain order. Account for between-chain variance."""
    ordered = sorted(chains, key=lambda c: c.index)
    if [c.index for c in ordered] != list(range(run.chains)):
        raise ValueError("expected each chain ID exactly once")
    if tuple(c.seed for c in ordered) != run.seeds:
        raise ValueError("unexpected or repeated seed")
    blocks = run.samples // run.block
    if any(len(c.energy) != blocks or len(c.radius) != blocks for c in ordered):
        raise ValueError("incomplete block summaries")
    energy = np.array([c.energy for c in ordered])
    radius = np.array([c.radius for c in ordered])
    mean = float(energy.mean())
    se = float(energy.std(ddof=1) / sqrt(energy.size))
    within = sum(c.energy_m2 for c in ordered)
    between = run.samples * float(np.sum((energy.mean(axis=1) - mean) ** 2))
    variance = (within + between) / (run.chains * run.samples - 1)
    return Estimate(
        mean,
        se,
        float(radius.mean()),
        float(radius.std(ddof=1) / sqrt(radius.size)),
        sum(c.acceptance for c in ordered) / run.chains,
        variance / se**2 if variance > 0 and se > 0 else None,
    )
