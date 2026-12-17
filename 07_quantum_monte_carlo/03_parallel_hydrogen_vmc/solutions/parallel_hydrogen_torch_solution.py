"""Batch hydrogen VMC over walkers. Keep the time axis sequential."""

import torch
from parallel_vmc import Chain, Run, combine, summarize
from torch import Tensor


def draws(run: Run, seed: int, device: torch.device) -> tuple[Tensor, Tensor]:
    """Match the draw order of one Chapter 2 PyTorch chain."""
    rng = torch.Generator(device=device).manual_seed(seed)
    steps = run.warmup + run.samples
    delta = run.width * torch.randn(
        (steps, 3), dtype=torch.float64, device=device, generator=rng
    )
    uniform = torch.rand(steps, dtype=torch.float64, device=device, generator=rng)
    return delta, torch.log1p(-uniform)


@torch.no_grad()
def run_chains(run: Run, device: str | torch.device = "cpu") -> list[Chain]:
    target = torch.device(device)
    seeds = run.seeds
    streams = [draws(run, seed, target) for seed in seeds]
    delta = torch.stack([pair[0] for pair in streams], dim=1)
    log_u = torch.stack([pair[1] for pair in streams], dim=1)
    del streams

    x = torch.zeros((run.chains, 3), dtype=torch.float64, device=target)
    x[:, 0] = 1.0
    radius = torch.linalg.vector_norm(x, dim=1)
    history = torch.empty((run.samples, run.chains), dtype=x.dtype, device=target)
    accepted = torch.zeros(run.chains, dtype=torch.int64, device=target)
    for t in range(run.warmup + run.samples):
        proposal = x + delta[t]
        new_radius = torch.linalg.vector_norm(proposal, dim=1)
        log_ratio = -2 * run.alpha * (new_radius - radius)
        move = log_u[t] < log_ratio.clamp(max=0.0)
        x = torch.where(move[:, None], proposal, x)
        radius = torch.where(move, new_radius, radius)
        if t >= run.warmup:
            history[t - run.warmup] = radius
            accepted += move

    if run.alpha == 1.0:
        energies = torch.full_like(history, -0.5)
    else:
        if bool((history == 0).any()):
            raise ValueError("singular local energy at the origin")
        energies = -(run.alpha**2) / 2 + (run.alpha - 1) / history

    # Move finished scalar series to the shared block analysis once.
    r = history.cpu().numpy()
    e = energies.cpu().numpy()
    rates = accepted.cpu().numpy() / run.samples
    return [
        summarize(run, i, seed, e[:, i], r[:, i], float(rates[i]))
        for i, seed in enumerate(seeds)
    ]


def main() -> None:
    run = Run()
    print(f"Batched PyTorch, CPU, chains = {run.chains}")
    print(combine(run, run_chains(run)))


if __name__ == "__main__":
    main()
