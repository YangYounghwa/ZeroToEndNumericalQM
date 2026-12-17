"""PyTorch learning implementation: one chain with explicit dtype and device."""

import torch
from torch import Tensor
from vmc_statistics import block_estimate, check_alpha, check_inputs, exact_energy


def local_energy(x: Tensor, alpha: float) -> Tensor:
    check_alpha(alpha)
    return alpha / 2 + (1 - alpha**2) * x.square() / 2


@torch.no_grad()
def sample(
    alpha: float,
    num_samples: int = 16384,
    warmup: int = 2048,
    proposal_width: float = 1.0,
    initial_x: float = 0.0,
    seed: int = 42,
    device: str | torch.device = "cpu",
) -> tuple[Tensor, float]:
    """Store all production moves, including repeated positions after rejection."""
    check_inputs(alpha, num_samples, warmup, proposal_width, initial_x, seed)
    target = torch.device(device)
    rng = torch.Generator(device=target).manual_seed(seed)
    steps = warmup + num_samples
    displacements = proposal_width * torch.randn(
        steps, dtype=torch.float64, device=target, generator=rng
    )
    log_uniforms = torch.log1p(
        -torch.rand(steps, dtype=torch.float64, device=target, generator=rng)
    )
    positions = torch.empty(num_samples, dtype=torch.float64, device=target)
    x = torch.tensor(initial_x, dtype=torch.float64, device=target)
    accepted = torch.zeros((), dtype=torch.int64, device=target)
    for i in range(steps):
        candidate = x + displacements[i]
        log_ratio = -alpha * (candidate.square() - x.square())
        moved = log_uniforms[i] < torch.clamp(log_ratio, max=0.0)
        x = torch.where(moved, candidate, x)
        if i >= warmup:
            positions[i - warmup] = x
            accepted += moved.to(torch.int64)
    return positions, accepted.item() / num_samples


def main() -> None:
    for alpha in (0.5, 0.8, 1.0, 1.5, 2.0):
        x, acceptance = sample(alpha)
        # Explicit reporting boundary: sampling and local energy stay in Torch.
        energies = local_energy(x, alpha).cpu().numpy()
        result = block_estimate(energies, 128)
        print(
            f"alpha={alpha:.2f} E={result.mean:.6f} +/- {result.stderr:.6f} "
            f"exact={exact_energy(alpha):.6f} acceptance={acceptance:.3f}"
        )


if __name__ == "__main__":
    main()
