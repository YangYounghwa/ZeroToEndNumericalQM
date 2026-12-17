# Project status - 2026-12-14: parallel hydrogen VMC

The [roadmap](ROADMAP.md) now places [parallel hydrogen VMC](07_quantum_monte_carlo/03_parallel_hydrogen_vmc/README.md)
between single-chain hydrogen and interacting helium. The course has 21 chapters.
Use the new learner checker to test personal files in `workbench/`.

## Checks on this Windows CPU host

- The full suite passed 375 tests. It skipped 14 CUDA checks.
- The new lesson passed 21 tests. It skipped one CUDA check.
- Both scalar samplers matched their corresponding Chapter 3 implementations.
- The learner checker rejected unfinished starters and an incorrect radius.
- NumPy gave identical chain summaries on 1, 2 and 4 CPU workers.
- Local MPI runs with 1, 2, 3 and 4 ranks matched the serial result.
- The three-rank learner check passed with the reference implementation.
- Ruff, formatting, strict mypy, the CPU smoke test and the lock check passed.

The optional `mpi` dependency group adds mpi4py. On Windows AMD64 it also
installs Intel MPI in the project environment. The default dependency set
is unchanged. No multi-node or GPU measurements were made.

The [validation report](07_quantum_monte_carlo/03_parallel_hydrogen_vmc/VALIDATION.md)
shows the error from duplicate streams. It records estimated errors at
several block lengths and measures fixed-work CPU performance. With four
workers, the median run time fell from 0.4466 s to 0.2204 s. The pool took
0.5497 s to start. Serial execution was faster for a single short job.
These values describe this run on this machine.

## Next step

Build interacting helium VMC. Use a six-coordinate configuration per chain.
Check the spin singlet and compare product and correlated trial states.

Earlier entries below describe the plan at the time of each review.

---

# Project status - 2026-12-05: hydrogen VMC

## Added chapter

[Hydrogen VMC](07_quantum_monte_carlo/02_hydrogen_vmc/README.md) is ready to study.
It follows oscillator VMC and prepares for interacting helium.

- Derived atomic units, Cartesian and radial densities, and exact radial moments.
- Derived the three-dimensional local energy and the electron-proton cusp.
- Added independent PyTorch and NumPy Cartesian Metropolis samplers.
- Added direct Gamma-radius sampling as an independent reference.
- Added theory, numerical-method notes, coding hints, starters, and a chapter plan.
- Generated alpha, block-length, sample-count, proposal-width, and warm-up studies.
- Tested the Cartesian Laplacian with autograd and exact moments with quadrature.
- Tested radial and angular sampling away from the zero-variance state.
- Preserved the earlier oscillator work and updated course navigation.

## Verification

- Full suite: 354 passed; 13 CUDA checks skipped on the CPU-only build.
- New hydrogen chapter: 22 passed; one CUDA check skipped.
- Strict mypy: 173 source files passed.
- Ruff lint and formatting checks passed.
- Both example scripts and the report generator completed.
- CPU smoke test passed for tensors, float64, eigensolver, and autograd.
- Git whitespace check passed. No dependency changes were needed.

The [validation report](07_quantum_monte_carlo/02_hydrogen_vmc/VALIDATION.md)
records statistical comparisons with the exact trial energy. It also shows
Coulomb divergence away from the exact cusp. No radius clipping is used.
Block independence still needs inspection. The model has a fixed proton and
one electron. It does not yet include electron correlation or periodic solids.

## Next step

Build helium VMC with two electron coordinates, electron repulsion, and the
spin-singlet symmetry requirement. Study the hydrogen lesson first if these
sampling and Coulomb concepts are new.

No commit, pull request, or merge was made.

---

# Project status - 2026-12-05

## Current direction

The goal is semiconductor electronic-structure QMC. The next learning chapter
is [harmonic-oscillator VMC](07_quantum_monte_carlo/01_harmonic_oscillator_vmc/README.md).
The Heisenberg chain remains an optional branch. Existing lesson code is unchanged.

## Added chapter

- Derived the local energy, exact energy, position moments, and energy variance.
- Added separate PyTorch and NumPy Metropolis samplers with local random generators.
- Added block error estimates, naive errors, and an effective-sample diagnostic.
- Added three starters, theory, method notes, coding hints, and a chapter plan.
- Generated alpha, block-size, sample-count, proposal-width, and starting-state studies.
- Added exact derivative checks, off-optimum moment checks, and rejection checks.
- Updated the course route and default test discovery.

## Verification

- Full suite: 332 passed; 12 CUDA checks skipped on the CPU-only build.
- New chapter: 18 passed; one CUDA check skipped.
- Strict mypy: 165 source files passed.
- Ruff lint and formatting checks passed.
- Both example scripts and the validation report generator completed.
- Independent backend energies agree within five estimated combined standard errors.
- No dependency changes were needed.

The [validation report](07_quantum_monte_carlo/01_harmonic_oscillator_vmc/VALIDATION.md)
shows why high acceptance alone does not establish good sampling. Block errors
still require inspection. The Gaussian scan is not a stochastic optimizer.
The chapter is ready to study. No commit, pull request, or merge was made.

## Next learning step

Read the VMC theory and implement the PyTorch starter. Complete the chapter
checks before extending to hydrogen and then interacting helium.

---

# Project status — 2026-11-14

## Reviewed state

The starting commit was `778ac1e`, which added the Hubbard dimer and clarified
exchange symmetry. It was pushed to origin/main. The working tree was clean.
The project had 17 chapters. The previous suite passed 291 tests with 10
CUDA checks skipped.

## Completed next step

Added [Phase 4 Chapter 1: Transverse-field Ising chain](04_exact_diagonalization/01_transverse_field_ising/README.md).
The project now has 18 chapters: seven stationary, five time-evolution, five
spin/few-body, and one many-body exact-diagonalization chapter.

- Defined open boundaries, Pauli normalization, and a fixed bit order.
- Added dense PyTorch construction with bit flips.
- Added independent NumPy/SciPy Kronecker-product construction.
- Added sparse low-energy eigenpairs with measured residuals.
- Added exact global spin-flip parity projection.
- Added batched magnetization and pair-correlation measurements.
- Added theory, numerical methods, coding hints, and three starters.
- Added exact-limit, critical-chain, symmetry, and input-validation tests.
- Generated a [validation report](04_exact_diagonalization/01_transverse_field_ising/VALIDATION.md).
- Updated chapter indexes and added Phase 4 to default pytest discovery.

The critical-chain study covers 2 through 12 sites. Ground-energy errors
are below 3e-14. Dense/sparse low-energy differences are below 6e-14 in the
reported comparisons. The maximum reported critical-chain sparse residual
is below 5e-12. The union of both parity spectra matches the full spectrum
within 5e-15 in the reported five-site check.

Finite-size changes are physical effects. They are reported separately from
numerical errors. The tolerance study shows why a small ground-energy error
alone does not establish the accuracy of every returned eigenvector.

## Verification

- Chapter tests: 23 passed, one CUDA check skipped.
- Full suite: 314 passed, 11 CUDA checks skipped.
- Strict mypy: 157 source files passed.
- Ruff lint and formatting checks passed.
- Both solution examples and the validation report generator ran successfully.
- CPU smoke test passed for tensors, float64, eigensolvers, and autograd.
- Git whitespace checks passed.

CUDA is unavailable in the installed CPU build. Dense construction is limited
to 10 sites. The sparse interface is limited to 14 sites; the report checks
through 12 sites. No dependency changes were needed. Commands used uv with
the repository-local cache. This chapter remains uncommitted.

## Next step

Add the Heisenberg spin chain. Derive total Z-magnetization conservation and
construct fixed-magnetization sectors directly. Check the two-site
singlet/triplet spectrum before studying longer chains and correlations.
