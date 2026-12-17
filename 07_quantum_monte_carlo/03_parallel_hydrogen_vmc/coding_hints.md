# Coding hints

## Shared interface

Read [parallel_vmc.py](solutions/parallel_vmc.py) first. Use the same
`Run` and `Chain` types in both starters. The checker supplies the module
search path. Import `summarize` from `parallel_vmc`.

Call `summarize(run, index, seed, energies, radii, acceptance)` once per
chain. The two arrays must be NumPy float64 vectors of length `run.samples`.
Use the fraction of accepted production steps. Return a list of summaries.

## PyTorch starter

| Quantity | Shape |
| --- | --- |
| Current positions | (chains, 3) |
| Displacements | (warmup + samples, chains, 3) |
| Log uniforms | (warmup + samples, chains) |
| Current radii and accept mask | (chains,) |
| Saved production radii | (samples, chains) |

1. Use one local `torch.Generator` per value in `run.seeds`.
2. Draw a float64 array with shape (steps, 3) first for each generator.
3. Draw its length-steps uniform vector next. Use `torch.log1p(-u)`.
4. Stack the chain arrays along dimension 1.
5. Start every walker at (1, 0, 0). Compute radii along the coordinate axis.
6. Compare log uniforms with the log acceptance ratio clipped above at zero.
7. Use a mask of shape (chains, 1) for the positions. Use (chains,) for radii.
8. Keep the old radius after a rejection. Store the current radius each
   production step. Exclude warm-up from the acceptance counter.
9. Apply the local-energy formula. Treat α = 1 separately. Keep singular
   radii visible when α differs from 1.
10. Convert finished observations to NumPy. Pass one column at a time to
    `summarize`. A flattened matrix interleaves different chains.

## NumPy starter

Use `import hydrogen_vmc_numpy_solution as hydrogen` inside your module.
This reuses the [validated scalar sampler](../02_hydrogen_vmc/solutions/hydrogen_vmc_numpy_solution.py).
Call `hydrogen.sample` with the settings from `run`. Pass the seed by
keyword. Use `hydrogen.local_energy` and `hydrogen.radii` on the positions.

Make one task for each (run, index) pair. Define the worker at module scope
so spawned processes can import it. Use `multiprocessing.get_context("spawn")`.
A pool's `starmap` unpacks the pairs. Keep the serial path for comparison.
Protect any code that starts processes with a main guard.

## Study and MPI exercises

The study starter runs your NumPy implementation. It includes process startup.
Time a persistent pool separately. Keep the four global IDs fixed. Test a
permutation of the result list. Try a repeated ID. Explain the difference.

For the MPI exercise, draw a table of ranks and chain IDs first. Write a
function that returns the IDs for one rank. Check that the union contains
every ID exactly once. Have every rank call the same gather operation.
Compare the sorted results on rank zero with the serial path. Read the
[MPI example](solutions/parallel_hydrogen_mpi.py) after your attempt.

Record the root seed, chain count, worker count, warm-up, production length,
block length, estimated errors and timing scope. Explain one failed check
and what it taught you.
