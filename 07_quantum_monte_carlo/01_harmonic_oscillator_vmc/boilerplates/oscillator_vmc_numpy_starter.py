"""Complete these functions after reading theory.md and coding_hints.md."""

import numpy as np
from numpy.typing import NDArray


def local_energy(x: NDArray[np.float64], alpha: float) -> NDArray[np.float64]:
    """Compute (H psi)/psi for each position."""
    raise NotImplementedError("Derive the two Gaussian derivatives first")


def sample(
    alpha: float,
    num_samples: int = 16384,
    warmup: int = 2048,
    proposal_width: float = 1.0,
    initial_x: float = 0.0,
    seed: int = 42,
) -> tuple[NDArray[np.float64], float]:
    """Return all production positions and the acceptance fraction."""
    raise NotImplementedError("Keep rejected moves; use a local generator")


def main() -> None:
    x, acceptance = sample(0.5)
    print(local_energy(x, 0.5).mean(), acceptance)


if __name__ == "__main__":
    main()
