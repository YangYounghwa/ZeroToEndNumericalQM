"""Use check_learner.py mpi to run this exercise under the MPI launcher."""

from parallel_vmc import Chain, Run


def assigned_ids(run: Run, rank: int, size: int) -> range:
    """Give each rank every size-th chain starting at rank."""
    # Check that every rank can receive at least one chain.
    raise NotImplementedError("Assign the global chain IDs")


def run_mpi(run: Run) -> list[Chain] | None:
    """Gather the chain summaries on rank zero."""
    # Import MPI from mpi4py. Get rank and size from MPI.COMM_WORLD.
    # Import run_chain from parallel_hydrogen_numpy_solution.
    # Use assigned_ids to select this rank's tasks.
    # All ranks must call gather. Only rank zero receives the groups.
    # Flatten the groups on rank zero. Return None on the other ranks.
    raise NotImplementedError("Gather complete summaries without sending positions")
