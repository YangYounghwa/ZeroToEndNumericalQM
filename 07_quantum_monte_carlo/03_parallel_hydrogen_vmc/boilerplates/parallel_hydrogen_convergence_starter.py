"""Design and run the studies before reading the supplied validation report."""

from time import perf_counter

import parallel_hydrogen_numpy_starter as cpu
from parallel_vmc import Run, combine


def main() -> None:
    run = Run()
    serial = cpu.run_chains(run, workers=1)
    for workers in (1, 2, 4):
        start = perf_counter()
        chains = cpu.run_chains(run, workers=workers)
        result = combine(run, chains)
        elapsed = perf_counter() - start
        if sorted(chains, key=lambda c: c.index) != sorted(
            serial, key=lambda c: c.index
        ):
            raise RuntimeError("worker count changed a chain")
        print(f"Workers = {workers}, {elapsed:.3f} s including startup", result)

    # Predict how the reported error changes if a chain is copied four times.
    # Compare your own results for 1, 2 and 4 workers at fixed total work.
    # Compare energies and radii across independent seeds and block sizes.
    # Separate startup time from repeated work. Record median elapsed time.
    # Report energy ESS per second, speedup and efficiency with units.
    # Compare an MPI gather with serial results when MPI is available.
    # Write your predictions and results in Markdown.


if __name__ == "__main__":
    main()
