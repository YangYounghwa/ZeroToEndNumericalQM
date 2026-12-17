# Parallel hydrogen VMC plan

Keep the one-electron Hamiltonian from Chapter 2. Change how the work is
distributed. This isolates scheduling and sampling errors before helium.

1. Fix the chain count, production length, warm-up and trial state.
2. Derive one random stream per global chain ID.
3. Apply a PyTorch Metropolis step to a batch of independent chains.
4. Use the previous NumPy sampler as a scalar reference.
5. Run those same chains on 1, 2 and 4 CPU workers.
6. Partition the chain IDs across MPI ranks in an optional exercise.
7. Return block statistics and verify complete chain coverage.
8. Test the learner's implementation separately from the supplied answers.
9. Measure duplicate-stream bias in the reported error, block sensitivity,
   serial agreement, elapsed time and effective energy samples per second.

Compare schedules within a backend using the same random streams. Compare
backends with analytical moments. Keep performance observations separate from
correctness tests. Leave electron interactions for the next chapter.
