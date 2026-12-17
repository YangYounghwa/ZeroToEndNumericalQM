"""Cartesian hydrogen VMC with an exponential trial state; atomic units."""

import numpy as np
from hydrogen_statistics import block_estimate, check_alpha, check_inputs, exact_energy
from numpy.typing import NDArray


def radii(positions: NDArray[np.float64]) -> NDArray[np.float64]:
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions must have shape (N, 3)")
    if not np.isfinite(positions).all():
        raise ValueError("positions must be finite")
    return np.asarray(np.linalg.norm(positions, axis=1), dtype=np.float64)


def local_energy(positions: NDArray[np.float64], alpha: float) -> NDArray[np.float64]:
    check_alpha(alpha)
    r = radii(positions)
    if alpha == 1.0:
        return np.full(r.shape, -0.5, dtype=np.float64)
    if np.any(r == 0):
        raise ValueError("local energy is singular at the origin when alpha != 1")
    return np.asarray(-(alpha**2) / 2 + (alpha - 1) / r, dtype=np.float64)


def sample(
    alpha: float,
    num_samples: int = 32768,
    warmup: int = 4096,
    proposal_width: float = 1.0,
    initial_position: tuple[float, float, float] = (1.0, 0.0, 0.0),
    seed: int = 42,
) -> tuple[NDArray[np.float64], float]:
    """Return every production position, including rejections, and acceptance."""
    check_inputs(alpha, num_samples, warmup, proposal_width, initial_position, seed)
    rng = np.random.default_rng(seed)
    steps = warmup + num_samples
    displacements = rng.normal(0, proposal_width, (steps, 3))
    log_uniforms = np.log(1 - rng.random(steps))
    positions = np.empty((num_samples, 3), dtype=np.float64)
    x = np.array(initial_position, dtype=np.float64)
    radius = float(np.linalg.norm(x))
    accepted = 0
    for i in range(steps):
        candidate = x + displacements[i]
        candidate_radius = float(np.linalg.norm(candidate))
        log_ratio = -2 * alpha * (candidate_radius - radius)
        moved = log_uniforms[i] < min(0.0, log_ratio)
        if moved:
            x = candidate
            radius = candidate_radius
        if i >= warmup:
            positions[i - warmup] = x
            accepted += int(moved)
    return positions, accepted / num_samples


def direct_sample(alpha: float, num_samples: int, seed: int = 0) -> NDArray[np.float64]:
    """Independent exact reference: Gamma radius and uniform direction."""
    check_inputs(alpha, num_samples, 0, 1.0, (1.0, 0.0, 0.0), seed)
    rng = np.random.default_rng(seed)
    r = rng.gamma(shape=3.0, scale=1 / (2 * alpha), size=num_samples)
    cosine = rng.uniform(-1.0, 1.0, num_samples)
    phi = rng.uniform(0.0, 2 * np.pi, num_samples)
    sine = np.sqrt(1 - cosine**2)
    direction = np.column_stack((sine * np.cos(phi), sine * np.sin(phi), cosine))
    return np.asarray(r[:, None] * direction, dtype=np.float64)


def main() -> None:
    for alpha in (0.7, 1.0, 1.3):
        x, acceptance = sample(alpha)
        result = block_estimate(local_energy(x, alpha), 256)
        print(
            f"alpha={alpha:.2f} E={result.mean:.6f} +/- {result.stderr:.6f} "
            f"exact={exact_energy(alpha):.6f} <r>={radii(x).mean():.5f} "
            f"acceptance={acceptance:.3f}"
        )


if __name__ == "__main__":
    main()
