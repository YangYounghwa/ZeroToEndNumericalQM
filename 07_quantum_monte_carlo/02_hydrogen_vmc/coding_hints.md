# Coding hints

Implement the PyTorch starter first. Use explicit float64 tensors.

1. Compute radii with `torch.linalg.vector_norm(positions, dim=1)`.
2. Implement the simplified local energy.
3. Handle alpha = 1 before division by radius.
4. Reject exact zero radius for alpha != 1.
5. Propose all three coordinates in one move.
6. Use the difference of radii in the log acceptance ratio.
7. Store rejected positions as repeated rows.
8. Convert finished observables to CPU NumPy at the analysis boundary.

Use shapes `(3,)` for a current position and `(N, 3)` for its history.
Use `torch.where` for accepted updates. Use `torch.no_grad` while sampling.
Use a local generator, not a global seed reset.

Do not add an r^2 factor to Cartesian acceptance. Do not use a one-dimensional
second derivative in the local energy. Do not replace r with max(r, epsilon).
Each of these choices changes the intended calculation.

Check <r>, <r^2>, and <1/r>. Check that coordinate means are zero within
uncertainty. Use normalized direction components to test angular isotropy.
At the exact state, energy alone cannot check these properties.

The small `hydrogen_statistics.py` module repeats the previous lesson's block
estimator so this chapter can run on its own. It does not provide an independent
cross-check of statistics. Exact block identities and direct independent draws
provide those checks.
