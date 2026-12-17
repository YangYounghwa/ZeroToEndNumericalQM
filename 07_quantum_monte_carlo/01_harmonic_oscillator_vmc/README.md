# Harmonic-oscillator VMC

This is the first Monte Carlo lesson on the route to semiconductor QMC.
Start here after the oscillator and its Gaussian variational exercise.
The remaining exact-diagonalization chapters and tensor networks are optional
before this lesson. The folder number preserves the existing course structure.

## Learning order

1. Read [theory.md](theory.md).
2. Read [numerical_method.md](numerical_method.md).
3. Use [coding_hints.md](coding_hints.md) to complete the PyTorch starter.
4. Compare with the NumPy implementation.
5. Complete the convergence starter.
6. Inspect [VALIDATION.md](VALIDATION.md).

## Run from the repository root

```powershell
uv --cache-dir .uv-cache run python 07_quantum_monte_carlo/01_harmonic_oscillator_vmc/solutions/oscillator_vmc_torch_solution.py
uv --cache-dir .uv-cache run python 07_quantum_monte_carlo/01_harmonic_oscillator_vmc/solutions/oscillator_vmc_numpy_solution.py
uv --cache-dir .uv-cache run python 07_quantum_monte_carlo/01_harmonic_oscillator_vmc/solutions/oscillator_vmc_convergence.py
uv --cache-dir .uv-cache run pytest 07_quantum_monte_carlo/01_harmonic_oscillator_vmc/tests
```

The convergence command regenerates the Markdown validation report.
The examples print one estimated standard error, not a guaranteed interval.
No new dependencies are required.

## Completion criteria

- Explain why the sampling density is |psi|^2.
- Derive the local energy and its analytical average.
- Retain rejected moves in the sample history.
- Check position moments away from alpha = 1.
- Explain why the naive error bar is too small for correlated samples.
- Inspect block-size stability before using a reported error bar.
- Locate the variational minimum near alpha = 1.
- Explain why zero energy variance cannot validate the sampler on its own.

Next, study [hydrogen VMC](../02_hydrogen_vmc/README.md).
Use [parallel hydrogen VMC](../03_parallel_hydrogen_vmc/README.md) to check
independent chains before adding a second electron in helium.
