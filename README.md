# Zero to End Numerical Quantum Mechanics

Learn numerical quantum mechanics with PyTorch toward distributed quantum Monte Carlo
(QMC) simulations of semiconductor electronic structure. Use NumPy for comparison
and SciPy for selected sparse solvers and propagation. Each chapter explains
the foundations it needs.

The project uses Python 3.14 through `uv`. The optional MPI exercise uses
the `mpi` dependency group. The other exercises require no MPI installation.

The project starts with small problems that have analytical solutions. It then
progresses toward many-body systems, tensor networks, quantum Monte Carlo, and
neural quantum states.

Develop one chapter at a time. Test its results against known results or
physical invariants before marking it complete.

## Short route to distributed QMC

Start with the infinite well and oscillator. Complete the Gaussian variational
exercise. Study the sparse 1D solver and radial hydrogen. Continue with
[oscillator VMC](07_quantum_monte_carlo/01_harmonic_oscillator_vmc/README.md),
[hydrogen VMC](07_quantum_monte_carlo/02_hydrogen_vmc/README.md) and
[parallel hydrogen VMC](07_quantum_monte_carlo/03_parallel_hydrogen_vmc/README.md).
The parallel chapter includes a checker for your own files. The full course
also covers time evolution, spin and exact diagonalization.

## Documents

- [Learning roadmap](ROADMAP.md)
- [Chapter structure and workflow](CHAPTER_GUIDE.md)
- [Chapter 1: Infinite square well](01_stationary_one_particle/01_infinite_square_well/README.md)
- [Chapter 2: Harmonic oscillator](01_stationary_one_particle/02_harmonic_oscillator/README.md)
- [Chapter 3: Finite square well](01_stationary_one_particle/03_finite_square_well/README.md)
- [Chapter 4: Double-well potential](01_stationary_one_particle/04_double_well_potential/README.md)
- [Chapter 5: General one-dimensional potential](01_stationary_one_particle/05_general_one_dimensional_potential/README.md)
- [Chapter 6: Radial hydrogen equation](01_stationary_one_particle/06_radial_hydrogen/README.md)
- [Chapter 7: Two-dimensional stationary problems](01_stationary_one_particle/07_two_dimensional_stationary/README.md)
- [Phase 2: Time evolution](02_time_evolution/README.md)
- [Phase 2, Chapter 1: Free Gaussian wave packet](02_time_evolution/01_free_gaussian_wave_packet/README.md)
- [Phase 2, Chapter 2: Harmonic wave packet](02_time_evolution/02_harmonic_wave_packet/README.md)
- [Phase 2, Chapter 3: Barrier scattering](02_time_evolution/03_barrier_scattering/README.md)
- [Phase 2, Chapter 4: Quantum tunnelling](02_time_evolution/04_quantum_tunnelling/README.md)
- [Phase 2, Chapter 5: Two-dimensional wave packets](02_time_evolution/05_two_dimensional_wave_packet/README.md)
- [Phase 3: Spin and few-body systems](03_spin_and_few_body/README.md)
- [Phase 3, Chapter 1: Spin in a magnetic field](03_spin_and_few_body/01_spin_in_magnetic_field/README.md)
- [Phase 3, Chapter 2: Two coupled spins](03_spin_and_few_body/02_two_coupled_spins/README.md)
- [Phase 3, Chapter 3: Bell states](03_spin_and_few_body/03_bell_states/README.md)
- [Phase 3, Chapter 4: Two particles on a lattice](03_spin_and_few_body/04_two_particles_on_lattice/README.md)
- [Phase 3, Chapter 5: Small Hubbard system](03_spin_and_few_body/05_small_hubbard_system/README.md)
- [Phase 4: Many-body exact diagonalization](04_exact_diagonalization/README.md)
- [Phase 4, Chapter 1: Transverse-field Ising chain](04_exact_diagonalization/01_transverse_field_ising/README.md)
- [Phase 7: Quantum Monte Carlo](07_quantum_monte_carlo/README.md)
- [First QMC lesson: Harmonic-oscillator VMC](07_quantum_monte_carlo/01_harmonic_oscillator_vmc/README.md)
- [Second QMC lesson: Hydrogen VMC](07_quantum_monte_carlo/02_hydrogen_vmc/README.md)
- [Third QMC lesson: Parallel hydrogen VMC](07_quantum_monte_carlo/03_parallel_hydrogen_vmc/README.md)
- [PyTorch troubleshooting](PYTORCH_TROUBLESHOOTING.md)
- [Code-quality tools](CODE_QUALITY.md)

## Main principles

1. Read the required physics and equation derivation in the chapter's
   `theory.md` before writing the implementation.
2. Implement and validate the PyTorch version first.
3. Compare with the NumPy reference and, where useful, its SciPy sparse method.
4. Learn tensor operations and batching early; introduce autograd and
   optimization through the oscillator extension. GPU execution is optional.
5. Check convergence and physical invariants. A plausible plot is not enough.
6. Use Python files and Markdown. Do not use notebooks.
7. Use `uv` for Python environments, dependencies, and commands.

## Current milestone

Phase 1 now ends with a general sparse 2D Cartesian stationary solver,
following the radial hydrogen symmetry reduction. Phase 2 Chapters 1 and 2
introduce Crank-Nicolson time evolution through free and harmonically confined
Gaussian packets. Both are checked against analytical dynamics and a small
matrix-exponential reference.

Phase 2 Chapter 3 adds rectangular-barrier scattering, probability-current and
region-budget checks, momentum-averaged transmission, and grid/domain/time
studies. Its [validation report](02_time_evolution/03_barrier_scattering/VALIDATION.md)
shows why a conserved norm or stable transmission alone is insufficient.

Phase 2 Chapter 4 adds FFT split-operator propagation, controlled incident
energy tails, and periodic-domain checks. Its
[validation report](02_time_evolution/04_quantum_tunnelling/VALIDATION.md) compares
spectral propagation with sparse finite differences and measures energy error.

Phase 2 Chapter 5 extends FFT propagation to two dimensions. Free Gaussian and
coupled-oscillator analytical solutions check tensor axes, area normalization,
center motion, covariance, and energy. Its
[validation report](02_time_evolution/05_two_dimensional_wave_packet/VALIDATION.md)
separates time, grid, and domain error.

Phase 3 Chapter 1 introduces spin-1/2 in a static magnetic field, Pauli
matrices, Bloch vectors, and measurement probabilities. Its
[validation report](03_spin_and_few_body/01_spin_in_magnetic_field/VALIDATION.md)
compares exact precession with matrix exponentials and measures CN phase error.

Phase 3 Chapter 2 builds tensor-product states and exchange-coupled spin
dynamics. Its [validation report](03_spin_and_few_body/02_two_coupled_spins/VALIDATION.md)
checks singlet/triplet energies, transfer under unequal fields, correlations,
and conservation laws appropriate to each field pattern.

Phase 3 Chapter 3 introduces density matrices, partial traces, and pure-state
entanglement entropy. Its [validation report](03_spin_and_few_body/03_bell_states/VALIDATION.md)
compares Bell states with classical mixtures, follows entanglement through an
exchange swap, and checks the treatment of tiny eigenvalues.

Phase 3 Chapter 4 compares distinguishable particles, bosons, and spin-polarized
fermions on an open lattice. Its
[validation report](03_spin_and_few_body/04_two_particles_on_lattice/VALIDATION.md)
checks basis projection against occupation-number hopping, exact pair-sum
spectra, and two-site pair correlations. It separates finite-size physics
from numerical error.

Phase 3 Chapter 5 adds a spinful Fermi-Hubbard dimer. Its
[validation report](03_spin_and_few_body/05_small_hubbard_system/VALIDATION.md)
checks fermion signs, exact spectra, double occupancy, and biased dynamics.
It separates the large-U exchange approximation from numerical error.

Phase 4 Chapter 1 adds the open transverse-field Ising chain. Its
[validation report](04_exact_diagonalization/01_transverse_field_ising/VALIDATION.md)
checks bit bases, parity sectors, sparse residuals, and exact critical-chain
energies. It separates finite-size physics from numerical error.

The QMC branch now includes [harmonic-oscillator VMC](07_quantum_monte_carlo/01_harmonic_oscillator_vmc/README.md)
and [hydrogen VMC](07_quantum_monte_carlo/02_hydrogen_vmc/README.md).
Hydrogen adds Cartesian sampling, radial measures, and the Coulomb cusp.
The [parallel VMC study](07_quantum_monte_carlo/03_parallel_hydrogen_vmc/VALIDATION.md)
compares independent chains with repeated streams. It measures startup,
speedup and effective samples per second. An MPI exercise checks that
changing the rank count preserves the scalar NumPy results.
The next chapter to build is interacting helium VMC.
The Heisenberg chain remains an optional exact-diagonalization extension.
