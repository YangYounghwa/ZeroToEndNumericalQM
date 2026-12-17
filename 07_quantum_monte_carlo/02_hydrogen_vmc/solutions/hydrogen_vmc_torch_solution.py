"""PyTorch learning implementation of three-dimensional hydrogen VMC."""

import torch
from hydrogen_statistics import block_estimate, check_alpha, check_inputs, exact_energy
from torch import Tensor


def radii(positions: Tensor) -> Tensor:
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions must have shape (N, 3)")
    if not bool(torch.isfinite(positions).all()):
        raise ValueError("positions must be finite")
    result: Tensor = torch.linalg.vector_norm(positions, dim=1)
    return result


def local_energy(positions: Tensor, alpha: float) -> Tensor:
    check_alpha(alpha)
    r = radii(positions)
    if alpha == 1.0:
        return torch.full_like(r, -0.5)
    if bool((r == 0).any()):
        raise ValueError("local energy is singular at the origin when alpha != 1")
    return -(alpha**2) / 2 + (alpha - 1) / r


@torch.no_grad()
def sample(
    alpha: float,
    num_samples: int = 32768,
    warmup: int = 4096,
    proposal_width: float = 1.0,
    initial_position: tuple[float, float, float] = (1.0, 0.0, 0.0),
    seed: int = 42,
    device: str | torch.device = "cpu",
) -> tuple[Tensor, float]:
    check_inputs(alpha, num_samples, warmup, proposal_width, initial_position, seed)
    target = torch.device(device)
    rng = torch.Generator(device=target).manual_seed(seed)
    steps = warmup + num_samples
    displacements = proposal_width * torch.randn(
        (steps, 3), dtype=torch.float64, device=target, generator=rng
    )
    log_uniforms = torch.log1p(
        -torch.rand(steps, dtype=torch.float64, device=target, generator=rng)
    )
    positions = torch.empty((num_samples, 3), dtype=torch.float64, device=target)
    x = torch.tensor(initial_position, dtype=torch.float64, device=target)
    radius = torch.linalg.vector_norm(x)
    accepted = torch.zeros((), dtype=torch.int64, device=target)
    for i in range(steps):
        candidate = x + displacements[i]
        candidate_radius = torch.linalg.vector_norm(candidate)
        log_ratio = -2 * alpha * (candidate_radius - radius)
        moved = log_uniforms[i] < torch.clamp(log_ratio, max=0.0)
        x = torch.where(moved, candidate, x)
        radius = torch.where(moved, candidate_radius, radius)
        if i >= warmup:
            positions[i - warmup] = x
            accepted += moved.to(torch.int64)
    return positions, accepted.item() / num_samples


def main() -> None:
    for alpha in (0.7, 1.0, 1.3):
        x, acceptance = sample(alpha)
        # Explicit analysis boundary: convert the finished energy series to NumPy.
        result = block_estimate(local_energy(x, alpha).cpu().numpy(), 256)
        print(
            f"alpha={alpha:.2f} E={result.mean:.6f} +/- {result.stderr:.6f} "
            f"exact={exact_energy(alpha):.6f} <r>={radii(x).mean().item():.5f} "
            f"acceptance={acceptance:.3f}"
        )


if __name__ == "__main__":
    main()
