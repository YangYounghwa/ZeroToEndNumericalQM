"""Copy this file to workbench. Run it through check_learner.py."""

import torch
from parallel_vmc import Chain, Run


@torch.no_grad()
def run_chains(run: Run, device: str | torch.device = "cpu") -> list[Chain]:
    """Return one block summary per chain."""
    # Import summarize from parallel_vmc when you need it.
    # Use run.seeds and one torch.Generator per chain.
    # Match the draw order in Chapter 2. Stack along the walker axis.
    # Evolve (chains, 3) positions. Keep a separate accept mask per chain.
    # Save all production radii. Count only production acceptances.
    # Compute local energies. Handle alpha = 1 before dividing by r.
    # Call summarize once per column of the (samples, chains) observations.
    raise NotImplementedError("Implement batched Metropolis updates")
