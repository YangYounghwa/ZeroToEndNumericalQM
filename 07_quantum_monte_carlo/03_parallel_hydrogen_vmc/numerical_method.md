# From a serial chain to a distributed estimate

## Fix the work before moving it

The default run uses 4 chains of 8,192 production steps. Each starts at
(1, 0, 0) bohr. Each discards 1,024 warm-up steps. The Gaussian width is
1 bohr. Set α to 0.7. The default block length is 256 steps. This gives
32 blocks per chain and 128 blocks in total.

Derive a seed from the global chain ID and the root seed with
`np.random.SeedSequence([chain_id, root_seed])`. Use the first 32-bit
word for both APIs. Check the resulting seeds for collisions before starting
the run. The [NumPy parallel RNG guide](https://numpy.org/doc/stable/reference/random/parallel.html)
explains how to combine a stable ID with a root seed. The short seeds are
convenient for this small comparison. At large scale, use longer streams
or a generator with independent keys. Unique labels alone cannot prove
statistical independence.

## Three ways to schedule the same chains

| Execution | Unit of work | Check |
| --- | --- | --- |
| PyTorch batch | One row per walker, one accept mask per step | Compare each column of observations with Chapter 2 PyTorch. |
| NumPy process pool | One complete scalar chain per task | Compare every summary with the serial NumPy run. |
| MPI | A fixed subset of chain IDs per rank | Gather summaries on rank zero. Check all IDs and compare with serial. |

PyTorch draws all Gaussian displacements for each chain before its uniforms.
This preserves the draw order of Chapter 2. The method uses float64. It
stacks chains along the second axis. A shared time loop applies independent
decisions. The batch uses one device. The CPU pool and MPI use the previous
NumPy sampler. Each worker only needs NumPy.

At fixed backend, device, numerical library and inputs, scheduling should
leave each scalar chain unchanged. Compare the two backends against physical
expectations. Their random draws differ even at equal integer seeds.
A change in run length also changes the point where the uniform draws start.

For MPI, rank k receives IDs k, k + P, k + 2P, and so on below the chain
count. With four chains and three ranks, the groups are (0, 3), (1) and (2).
A simple mean of three rank means gives too little weight to the first rank.
Gather the chain summaries with [mpi4py](https://mpi4py.readthedocs.io/en/stable/tutorial.html).
Sort them by chain ID. Check that each ID occurs once. Verify its expected
seed and block count. Use equal weight for each block of the same length.

## Data and cost

For each chain, send its ID, seed, energy and radius block means, centered
energy sum of squares and acceptance fraction. Use the formulas in
[theory.md](theory.md) to pool the statistics. The code requires at least
16 complete blocks per chain. This is a size check. Inspect block stability
separately. Never interleave time samples from different chains before
forming blocks.

For C chains, W warm-up steps, N production steps and block length b, total
sampling work scales as O(C(N + W)). The PyTorch batch holds O(C(N + W))
values. A NumPy worker keeps O(N + W) temporary trajectory data. Rank zero
receives O(CN/b) block data. A production implementation can accumulate
blocks while sampling to reduce local storage. Very large runs can reduce
statistics across ranks after checking the assignments.

## Measure strong scaling

Keep the number of chains and steps fixed. Change the number of workers P.
The reference timing uses 32,768 production steps and 4,096 warm-up steps
per chain. It starts a fresh process pool and waits for every worker at a
barrier. It then measures three runs in the same pool. The one-worker case
runs in the parent. Use the median run time T(P).

- Speedup is T(1) / T(P).
- Parallel efficiency is speedup / P.
- Effective energy samples per second equal energy ESS / T(P).
- For a single job, also include process startup and shutdown costs.

A short job may finish sooner on one core. A pool can amortize startup over
many jobs. Test this prediction on your own computer. Compare error bars
before comparing throughput. The memory diagnostic uses Python tracemalloc
on one separate serial task. It does not measure total process memory.

The MPI example tests communication and assignment. It does not measure
multi-node performance. [QMCPACK](https://qmcpack.readthedocs.io/en/v4.4.0/methods.html)
also separates the walker population from its assignment to MPI ranks.
Population control in diffusion Monte Carlo needs additional coordination.
