# Hydrogen VMC

This lesson extends oscillator VMC to an electron around a fixed proton.
It introduces Cartesian sampling in three dimensions, radial volume factors,
and the electron-nucleus cusp. Its samplers provide the reference for the
parallel exercise.

## Learning order

1. Read [theory.md](theory.md).
2. Read [numerical_method.md](numerical_method.md).
3. Complete the PyTorch starter using [coding_hints.md](coding_hints.md).
4. Compare with the NumPy solution and direct reference sampler.
5. Complete the convergence starter.
6. Inspect [VALIDATION.md](VALIDATION.md).

Prerequisites are the oscillator VMC lesson and basic hydrogen physics.
The [earlier radial solver](../../01_stationary_one_particle/06_radial_hydrogen/README.md)
provides useful background. No new package is required.

## Run from the repository root

```powershell
uv --cache-dir .uv-cache run python 07_quantum_monte_carlo/02_hydrogen_vmc/solutions/hydrogen_vmc_torch_solution.py
uv --cache-dir .uv-cache run python 07_quantum_monte_carlo/02_hydrogen_vmc/solutions/hydrogen_vmc_numpy_solution.py
uv --cache-dir .uv-cache run python 07_quantum_monte_carlo/02_hydrogen_vmc/solutions/hydrogen_vmc_convergence.py
uv --cache-dir .uv-cache run pytest 07_quantum_monte_carlo/02_hydrogen_vmc/tests
```

The convergence command writes the validation report. Reported uncertainties
are estimated standard errors. The examples use atomic units and CPU execution.

## Completion criteria

- Distinguish density per unit volume from density per unit radius.
- Derive the three-dimensional local energy.
- Explain cancellation of the Coulomb singularity at the exact cusp.
- Verify radial moments and angular isotropy away from the energy minimum.
- Use an independent sampler as a benchmark.
- Inspect block-size and initial-position sensitivity.
- Explain why close nuclear approaches affect error estimates.

## Next step

Compare the α = 1 radius with the radial grid result. Explain why its
statistical error can remain nonzero when the energy variance vanishes.
Continue with [parallel hydrogen VMC](../03_parallel_hydrogen_vmc/README.md).
Keep this Hamiltonian fixed while distributing the sampling work. Helium
will add electron repulsion and spin-singlet symmetry after that check.
