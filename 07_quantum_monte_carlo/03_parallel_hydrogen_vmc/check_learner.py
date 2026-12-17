"""Run a named learner file against the previous chapter's scalar samplers."""

import argparse
import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "solutions"))
sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "02_hydrogen_vmc" / "solutions")
)
from parallel_vmc import Chain, Run, combine, summarize


def reference(run: Run, backend: str) -> list[Chain]:
    scalar = import_module(f"hydrogen_vmc_{backend}_solution")
    result = []
    for index, seed in enumerate(run.seeds):
        x, rate = scalar.sample(
            run.alpha, run.samples, run.warmup, run.width, seed=seed
        )
        energies = np.asarray(scalar.local_energy(x, run.alpha))
        radii = np.asarray(scalar.radii(x))
        result.append(summarize(run, index, seed, energies, radii, rate))
    return result


def verify(module: ModuleType, backend: str) -> None:
    for alpha in (0.7, 1.0):
        run = Run(
            alpha=alpha, chains=3, samples=512, warmup=100, block=32, root_seed=17
        )
        expected = reference(run, backend)
        if backend == "torch":
            actual = module.run_chains(run)
        else:
            actual = module.run_chains(run, workers=2)
        combine(run, actual)
        for a, b in zip(sorted(actual, key=lambda c: c.index), expected, strict=True):
            np.testing.assert_allclose(a.energy, b.energy, rtol=1e-12, atol=1e-13)
            np.testing.assert_allclose(a.radius, b.radius, rtol=1e-12, atol=1e-13)
            np.testing.assert_allclose(
                [a.energy_m2, a.acceptance],
                [b.energy_m2, b.acceptance],
                rtol=1e-12,
                atol=1e-13,
            )


def verify_mpi(module: ModuleType) -> None:
    comm = import_module("mpi4py.MPI").COMM_WORLD
    run = Run(samples=1024, warmup=128, block=64)
    ids = list(module.assigned_ids(run, comm.rank, comm.size))
    groups = comm.allgather(ids)
    expected = [list(range(rank, run.chains, comm.size)) for rank in range(comm.size)]
    if groups != expected:
        raise AssertionError(f"expected assignments {expected}, received {groups}")
    actual = module.run_mpi(run)
    if comm.rank == 0:
        if actual is None or sorted(actual, key=lambda c: c.index) != reference(
            run, "numpy"
        ):
            raise AssertionError("rank zero must return every scalar chain summary")
        print(f"Checked {run.chains} chains across {comm.size} MPI ranks.")
    elif actual is not None:
        raise AssertionError("only rank zero should return the summaries")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("torch", "numpy", "study", "mpi"))
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    path = args.file.resolve(strict=True)
    if path.suffix != ".py" or not path.stem.isidentifier():
        parser.error("supply a Python module file with a valid module name")
    sys.path.insert(0, str(path.parent))
    module = import_module(path.stem)
    if not module.__file__ or Path(module.__file__).resolve() != path:
        parser.error("module name conflict. Rename your file.")
    if args.backend == "study":
        print(f"Running {path}", flush=True)
        module.main()
        return
    print(f"Checking {path}", flush=True)
    if args.backend == "mpi":
        verify_mpi(module)
        return
    verify(module, args.backend)
    print("All three chains match Chapter 2 at alpha = 0.7 and 1.0.")


if __name__ == "__main__":
    main()
