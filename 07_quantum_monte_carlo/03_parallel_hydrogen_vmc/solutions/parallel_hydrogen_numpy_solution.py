"""Use the Chapter 2 scalar NumPy chain as the unit of CPU work."""

import argparse
import sys
from multiprocessing import get_context
from pathlib import Path

from parallel_vmc import Chain, Run, combine, summarize

# Keep one scalar reference across the two numbered chapter folders.
sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "02_hydrogen_vmc" / "solutions")
)
import hydrogen_vmc_numpy_solution as hydrogen


def run_chain(run: Run, index: int) -> Chain:
    seed = run.chain_seed(index)
    x, acceptance = hydrogen.sample(
        run.alpha, run.samples, run.warmup, run.width, seed=seed
    )
    return summarize(
        run,
        index,
        seed,
        hydrogen.local_energy(x, run.alpha),
        hydrogen.radii(x),
        acceptance,
    )


def run_chains(run: Run, workers: int = 1) -> list[Chain]:
    if type(workers) is not int or not 1 <= workers <= run.chains:
        raise ValueError("workers must be between 1 and the chain count")
    tasks = [(run, i) for i in range(run.chains)]
    if workers == 1:
        return [run_chain(*task) for task in tasks]
    with get_context("spawn").Pool(workers) as pool:
        return pool.starmap(run_chain, tasks, chunksize=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    run = Run()
    results = run_chains(run, args.workers)
    print(f"CPU workers = {args.workers}, chains = {run.chains}")
    print(combine(run, results))


if __name__ == "__main__":
    main()
