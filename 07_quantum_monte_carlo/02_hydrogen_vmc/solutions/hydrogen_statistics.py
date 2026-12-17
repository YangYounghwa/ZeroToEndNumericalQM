"""Input checks, exact hydrogen references, and block analysis."""

from dataclasses import dataclass
from math import isfinite, sqrt

import numpy as np
from numpy.typing import NDArray


def check_alpha(alpha: float) -> None:
    if not isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be positive and finite")


def check_inputs(
    alpha: float,
    num_samples: int,
    warmup: int,
    proposal_width: float,
    initial_position: tuple[float, float, float],
    seed: int,
) -> None:
    check_alpha(alpha)
    for name, value, minimum in (
        ("num_samples", num_samples, 2),
        ("warmup", warmup, 0),
        ("seed", seed, 0),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if not isfinite(proposal_width) or proposal_width <= 0:
        raise ValueError("proposal_width must be positive and finite")
    if len(initial_position) != 3 or not all(isfinite(x) for x in initial_position):
        raise ValueError("initial_position must contain three finite coordinates")
    if not any(x != 0 for x in initial_position):
        raise ValueError("initial_position must be away from the origin")


def exact_energy(alpha: float) -> float:
    check_alpha(alpha)
    return alpha**2 / 2 - alpha


def exact_variance(alpha: float) -> float:
    check_alpha(alpha)
    return alpha**2 * (alpha - 1) ** 2


@dataclass(frozen=True)
class Estimate:
    mean: float
    stderr: float
    naive_stderr: float
    effective_samples: float | None
    blocks: int
    block_size: int


def block_estimate(values: NDArray[np.float64], block_size: int) -> Estimate:
    """Estimate SE from block means; independence of blocks must be checked."""
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("values must be a finite one-dimensional array")
    if (
        isinstance(block_size, bool)
        or not isinstance(block_size, int)
        or block_size < 1
    ):
        raise ValueError("block_size must be a positive integer")
    n = values.size
    if n % block_size or n // block_size < 16:
        raise ValueError("require at least 16 complete blocks and no remainder")
    means = values.reshape(-1, block_size).mean(axis=1)
    variance = float(np.var(values, ddof=1))
    stderr = sqrt(float(np.var(means, ddof=1)) / means.size)
    effective = variance / stderr**2 if variance > 0 and stderr > 0 else None
    return Estimate(
        float(values.mean()),
        stderr,
        sqrt(variance / n),
        effective,
        means.size,
        block_size,
    )
