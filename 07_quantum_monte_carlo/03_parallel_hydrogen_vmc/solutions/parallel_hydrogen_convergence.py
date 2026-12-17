"""Generate the parallel hydrogen VMC validation and CPU timing tables."""

import argparse
import platform
import sys
import tracemalloc
from dataclasses import replace
from multiprocessing import get_context
from multiprocessing.pool import Pool
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from parallel_hydrogen_numpy_solution import run_chain, run_chains
from parallel_vmc import Chain, Run, combine

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "02_hydrogen_vmc" / "solutions")
)
import hydrogen_vmc_numpy_solution as hydrogen
from hydrogen_statistics import block_estimate, exact_energy


def physics_study(run: Run) -> list[str]:
    # Avoid importing PyTorch in the NumPy pool workers.
    import parallel_hydrogen_torch_solution as tv
    import torch

    lines = [
        "# Parallel hydrogen VMC validation",
        "",
        f"{platform.system()} {platform.machine()}, Python {platform.python_version()}, "
        f"NumPy {np.__version__}, PyTorch {torch.__version__}. CPU, float64.",
        "Energies use hartree. Radii use bohr. SE is one estimated standard error.",
        "",
        "## Physics checks",
        "",
        f"{run.chains} chains, {run.samples} production steps per chain, "
        f"{run.warmup} warm-up steps, width {run.width}, block length {run.block}.",
        f"Root seed {run.root_seed}. Chain seeds in ID order are {run.seeds}.",
        "",
        "| alpha | Method | Energy | SE | Exact trial energy | Mean r | SE | Exact mean r | Acceptance |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for alpha in (0.7, 1.0, 1.3):
        case = replace(run, alpha=alpha)
        for label, results in (
            ("PyTorch batch", tv.run_chains(case)),
            ("NumPy serial", run_chains(case)),
        ):
            s = combine(case, results)
            exact = exact_energy(alpha)
            if abs(s.energy - exact) > 6 * s.energy_se + 1e-14:
                raise RuntimeError("energy outside the regression tolerance")
            if abs(s.radius - 1.5 / alpha) > 6 * s.radius_se:
                raise RuntimeError("radius outside the regression tolerance")
            lines.append(
                f"| {alpha} | {label} | {s.energy:.7f} | {s.energy_se:.7f} | "
                f"{exact:.7f} | {s.radius:.6f} | {s.radius_se:.6f} | "
                f"{1.5 / alpha:.6f} | {s.acceptance:.3f} |"
            )
    # Follow up the largest radius discrepancy with a longer, fresh run.
    longer = replace(run, alpha=1.3, samples=32768, warmup=4096, root_seed=43)
    followup = combine(longer, tv.run_chains(longer))
    return [
        *lines,
        "",
        "Both observables pass a broad six-SE regression check. At alpha = 1 the",
        "energy is constant. Only the radius in this table tests sampling there.",
        "The backends use different random number generators.",
        "",
        "A six-SE pass can hide a large deviation. Compare the PyTorch radius at",
        "alpha = 1.3 with the exact value. A fresh PyTorch run at the same alpha",
        "uses root seed 43, 4096 warm-up steps and 32768 production steps per chain.",
        f"It gives mean radius {followup.radius:.6f} +/- {followup.radius_se:.6f}.",
        "Both length and seed changed. This check cannot isolate either effect.",
    ]


def duplicate_study(run: Run) -> list[str]:
    # Deliberately bypass the ID and seed checks for this negative control.
    x, _ = hydrogen.sample(run.alpha, run.samples, run.warmup, run.width, seed=42)
    e = hydrogen.local_energy(x, run.alpha)
    single = block_estimate(e, run.block)
    repeated = block_estimate(np.tile(e, run.chains), run.block)
    independent = combine(run, run_chains(run))
    return [
        "",
        "## Repeated-stream experiment",
        "",
        f"NumPy, alpha = {run.alpha}, {run.samples} production steps per chain, "
        f"{run.warmup} warm-up steps, width {run.width}, block length {run.block}.",
        "",
        "| Input | Mean energy | Reported SE |",
        "|---|---|---|",
        f"| One chain, seed 42 | {single.mean:.7f} | {single.stderr:.7f} |",
        f"| Four copies of that chain | {repeated.mean:.7f} | {repeated.stderr:.7f} (invalid) |",
        f"| Four distinct streams | {independent.energy:.7f} | {independent.energy_se:.7f} |",
        "",
        "Copying the trajectory mimics restarting the same sampler with identical",
        "inputs. The copies add no information. The apparent reduction in SE is false.",
        "The normal aggregation path rejects repeated chain IDs or unexpected seeds.",
        "It cannot identify a worker that silently uses a different seed from the",
        "one it reports. This is why we also check individual chains against Chapter 2.",
    ]


def block_study(run: Run) -> list[str]:
    lines = [
        "",
        "## Dependence on block length and root seed",
        "",
        f"NumPy, alpha = {run.alpha}, {run.chains} chains of {run.samples} production "
        f"steps, warm-up {run.warmup}, width {run.width}.",
        "Each row uses the same trajectories for all block lengths.",
        "",
        "| Root seed | Energy | SE at 1 | SE at 32 | SE at 128 | SE at 256 | SE at 512 |",
        "|---|---|---|---|---|---|---|",
    ]
    for root in (42, 43, 44, 45):
        case = replace(run, root_seed=root)
        series = []
        for seed in case.seeds:
            x, _ = hydrogen.sample(
                case.alpha, case.samples, case.warmup, case.width, seed=seed
            )
            series.append(hydrogen.local_energy(x, case.alpha))
        # Each chain length is divisible by each block length. No block straddles chains.
        energies = np.concatenate(series)
        errors = [block_estimate(energies, b).stderr for b in (1, 32, 128, 256, 512)]
        lines.append(
            f"| {root} | {energies.mean():.7f} | "
            + " | ".join(f"{se:.7f}" for se in errors)
            + " |"
        )
    return [
        *lines,
        "",
        "Length one ignores correlation. Inspect the spread across longer blocks",
        "and independent runs. Extend the chains if the error scale keeps changing.",
        "These four seeds cannot establish confidence interval coverage.",
    ]


def timed_batches(run: Run, serial: list[Chain], pool: Pool | None) -> float:
    tasks = [(run, i) for i in range(run.chains)]
    elapsed = []
    for _ in range(3):
        start = perf_counter()
        if pool is None:
            results = run_chains(run)
        else:
            results = pool.starmap(run_chain, tasks, chunksize=1)
        combine(run, results)
        elapsed.append(perf_counter() - start)
        if results != serial:
            raise RuntimeError("worker count changed a chain summary")
    return median(elapsed)


def scaling_study(run: Run) -> list[str]:
    serial = run_chains(run)
    ess = combine(run, serial).energy_ess
    if ess is None:
        raise ValueError("use a nonconstant energy for timing")
    baseline = timed_batches(run, serial, None)
    lines = [
        "",
        "## Fixed-work CPU study",
        "",
        f"NumPy, alpha = {run.alpha}, root seed {run.root_seed}, {run.chains} chains, "
        f"{run.samples} production steps each, warm-up {run.warmup}, width {run.width}, "
        f"block length {run.block}. Estimated energy ESS = {ess:.1f}.",
        "",
        "| Workers | Pool startup (s) | Run (s) | Speedup | Efficiency | Energy ESS/s |",
        "|---|---|---|---|---|---|",
        f"| 1 | 0 | {baseline:.4f} | 1.00 | 100% | {ess / baseline:.0f} |",
    ]
    ctx = get_context("spawn")
    for workers in (2, 4):
        ready = ctx.Barrier(workers + 1, timeout=60)
        start = perf_counter()
        with ctx.Pool(workers, initializer=ready.wait) as pool:
            ready.wait()
            startup = perf_counter() - start
            elapsed = timed_batches(run, serial, pool)
        speedup = baseline / elapsed
        lines.append(
            f"| {workers} | {startup:.4f} | {elapsed:.4f} | {speedup:.2f} | "
            f"{speedup / workers:.1%} | {ess / elapsed:.0f} |"
        )
    tracemalloc.start()
    run_chain(run, 0)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return [
        *lines,
        "",
        "Every chain summary matched the serial result. The single worker runs",
        "in the parent. Pool startup ends when every worker reaches a barrier.",
        "Run time is the median of three repeats of the same work. It includes",
        "warm-up, sampling, summary transfer and aggregation. It excludes pool",
        "startup and teardown. Repeats do not increase the effective sample count.",
        "For a single job, compare startup plus run time with the serial time.",
        "",
        f"One separate serial task peaked at {peak / 2**20:.2f} MiB of traced",
        "allocations. This excludes untraced native memory and other processes.",
        "The worker sends block means and scalar diagnostics. It keeps the full",
        "trajectory locally. These timings depend on the host and current load.",
        "This test covers one machine. Use the MPI check separately.",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "VALIDATION.md",
    )
    args = parser.parse_args()
    run = Run()
    long_run = replace(run, samples=32768, warmup=4096)
    lines = physics_study(run)
    lines.extend(duplicate_study(long_run))
    lines.extend(block_study(run))
    lines.extend(scaling_study(long_run))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
