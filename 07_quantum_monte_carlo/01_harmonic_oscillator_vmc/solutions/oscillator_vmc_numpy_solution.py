"""NumPy reference: one Gaussian random-walk Metropolis chain."""

import numpy as np
from numpy.typing import NDArray
from vmc_statistics import block_estimate, check_alpha, check_inputs, exact_energy


def local_energy(x: NDArray[np.float64], alpha: float) -> NDArray[np.float64]:
    check_alpha(alpha)
    return np.asarray(alpha / 2 + (1 - alpha**2) * x**2 / 2, dtype=np.float64)


def sample(
    alpha: float,
    num_samples: int = 16384,
    warmup: int = 2048,
    proposal_width: float = 1.0,
    initial_x: float = 0.0,
    seed: int = 42,
) -> tuple[NDArray[np.float64], float]:
    """Return every post-warm-up position and production acceptance fraction."""
    check_inputs(alpha, num_samples, warmup, proposal_width, initial_x, seed)
    rng = np.random.default_rng(seed)
    steps = warmup + num_samples
    displacements = rng.normal(0, proposal_width, steps)
    log_uniforms = np.log(1 - rng.random(steps))
    positions = np.empty(num_samples, dtype=np.float64)
    x = initial_x
    accepted = 0
    for i in range(steps):
        candidate = x + float(displacements[i])
        log_ratio = -alpha * (candidate**2 - x**2)
        moved = log_uniforms[i] < min(0.0, log_ratio)
        if moved:
            x = candidate
        if i >= warmup:
            positions[i - warmup] = x
            accepted += int(moved)
    return positions, accepted / num_samples


def main() -> None:
    for alpha in (0.5, 0.8, 1.0, 1.5, 2.0):
        x, acceptance = sample(alpha)
        result = block_estimate(local_energy(x, alpha), 128)
        print(
            f"alpha={alpha:.2f} E={result.mean:.6f} +/- {result.stderr:.6f} "
            f"exact={exact_energy(alpha):.6f} acceptance={acceptance:.3f}"
        )


if __name__ == "__main__":
    main()
