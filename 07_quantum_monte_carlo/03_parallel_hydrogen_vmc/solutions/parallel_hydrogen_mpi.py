"""Gather hydrogen VMC block summaries at rank zero. Use the optional mpi group."""

import argparse
from importlib import import_module

from parallel_hydrogen_numpy_solution import run_chain, run_chains
from parallel_vmc import Chain, Run, combine


def assigned_ids(run: Run, rank: int, size: int) -> range:
    if not 0 <= rank < size <= run.chains:
        raise ValueError("require 0 <= rank < size <= chain count")
    return range(rank, run.chains, size)


def run_mpi(run: Run) -> list[Chain] | None:
    """Return summaries on rank zero. All ranks must participate in gather."""
    # Import the optional runtime only when launching this exercise.
    comm = import_module("mpi4py.MPI").COMM_WORLD
    ids = assigned_ids(run, comm.rank, comm.size)
    local = [run_chain(run, i) for i in ids]
    groups = comm.gather(local, root=0)
    if comm.rank != 0:
        return None
    return sorted((c for group in groups for c in group), key=lambda c: c.index)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="rerun serially on rank zero"
    )
    args = parser.parse_args()
    run = Run()
    results = run_mpi(run)
    if results is not None:
        size = import_module("mpi4py.MPI").COMM_WORLD.size
        print(f"MPI ranks = {size}, chains = {run.chains}")
        print(combine(run, results))
        if args.check:
            if results != run_chains(run):
                raise RuntimeError("MPI chain summaries differ from serial results")
            print("Every chain summary matches the serial run.")


if __name__ == "__main__":
    main()
