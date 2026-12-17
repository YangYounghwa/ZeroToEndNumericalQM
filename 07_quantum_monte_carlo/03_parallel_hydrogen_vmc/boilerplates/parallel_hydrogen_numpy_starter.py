"""Copy this file to workbench. Run it through check_learner.py."""

from parallel_vmc import Chain, Run


def run_chain(run: Run, index: int) -> Chain:
    # The checker puts Chapter 2 on the module search path.
    # Import hydrogen_vmc_numpy_solution and parallel_vmc.summarize.
    # Use run.chain_seed(index). Return block means and scalar diagnostics.
    raise NotImplementedError("Implement one scalar task")


def run_chains(run: Run, workers: int = 1) -> list[Chain]:
    # Validate workers. Use ordinary calls for the serial baseline.
    # Make one task for each global index. Use a spawn pool for workers > 1.
    # Keep pool creation inside this function. Keep run_chain at module scope.
    raise NotImplementedError("Distribute complete chains")
