"""Complete the Cartesian hydrogen VMC calculation."""

from torch import Tensor


def local_energy(positions: Tensor, alpha: float) -> Tensor:
    """Return N energies for an (N, 3) position array."""
    raise NotImplementedError("Derive the radial Laplacian and treat the cusp")


def sample(
    alpha: float,
    num_samples: int = 32768,
    warmup: int = 4096,
    proposal_width: float = 1.0,
    initial_position: tuple[float, float, float] = (1.0, 0.0, 0.0),
    seed: int = 42,
) -> tuple[Tensor, float]:
    """Return production positions and the acceptance fraction."""
    raise NotImplementedError("Use Cartesian proposals and retain rejected rows")


def main() -> None:
    positions, acceptance = sample(0.7)
    print(local_energy(positions, 0.7).mean(), acceptance)


if __name__ == "__main__":
    main()
