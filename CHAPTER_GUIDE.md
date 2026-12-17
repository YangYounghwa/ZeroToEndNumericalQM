# Chapter Structure and Workflow

## Standard Chapter Layout

Give each subject its own folder.

```text
chapter_name/
├── theory.md
├── numerical_method.md
├── coding_hints.md
├── boilerplates/
│   ├── problem_name_numpy_starter.py
│   ├── problem_name_torch_starter.py
│   └── problem_name_convergence_starter.py
├── solutions/
│   ├── problem_name_numpy_solution.py
│   ├── problem_name_torch_solution.py
│   └── problem_name_convergence.py
└── tests/
    ├── test_problem_name_numpy.py
    └── test_problem_name_torch.py
```

Do not use `.ipynb` files.

PyTorch is the main learning target. Introduce foundations in the chapter that
needs them, not in a separate Phase 0 folder. NumPy provides comparisons, and
SciPy is a limited numerical reference for sparse problems.

## `theory.md`

Explain:

- the physical system;
- the assumptions;
- the governing equations;
- the boundary and initial conditions;
- important observables;
- known analytical results;
- expected physical behavior.

Derive the required quantum equations in this file. Explain every term used
in the code. Omit formalism that does not help solve or check the problem.
The learner does not need to repeat the full derivation by hand.

## `numerical_method.md`

Explain:

- how the continuous equation becomes a discrete problem;
- the algorithm step by step;
- accuracy and error order;
- stability conditions;
- computational time and memory costs;
- numerical failure modes;
- appropriate validation tests.

## `coding_hints.md`

Provide guidance without giving the complete implementation:

- expected array shapes;
- recommended functions;
- pseudocode;
- dtype choices;
- boundary-condition handling;
- tests to write;
- common mistakes.

## NumPy Implementation

`problem_name_numpy_solution.py` is the reference implementation. It should
prioritize:

- clear equations;
- explicit array shapes;
- vectorized operations;
- correct complex dtypes;
- small, testable functions;
- minimal hidden state.

Check correctness and convergence before optimizing code.

## PyTorch Implementation

`problem_name_torch_solution.py` is the primary learning implementation. Validate
it against physics and then compare with the NumPy reference. It must handle:

- explicit `dtype`;
- explicit device selection;
- tensor shape checks;
- conversion to NumPy only at clear boundaries;
- reproducible random seeds when randomness is used.

PyTorch exercises develop these skills as the physics needs them:

- automatic differentiation;
- gradient-based optimization;
- GPU execution;
- batched calculations;
- large tensor contractions.

PyTorch may not be faster than NumPy for small dense eigenvalue problems.
Use the early chapters to learn the API and compare results.

## Experiment File

`problem_name_convergence.py` should run controlled investigations such as:

- error versus grid spacing;
- error versus time-step size;
- runtime versus system size;
- memory use versus basis size;
- convergence versus iteration count;
- convergence versus tensor-network bond dimension.

Keep reusable algorithms out of the experiment file.

## Chapter Workflow

1. Read the physical explanation and equation derivation in `theory.md`.
2. Understand the discretization in `numerical_method.md`.
3. Implement the PyTorch version using `coding_hints.md`.
4. Test your own module against an analytical or trusted reference result.
5. Perform separate grid, domain, and time-step studies where applicable.
6. Read or implement the NumPy comparison; use its SciPy sparse method when useful.
7. Compare identical physical and numerical parameters within a defined tolerance.
8. Record errors, limitations, and conclusions.
9. Start the next chapter only after the completion criteria pass.

The default suite imports supplied solutions. For an exercise, check the
module path before trusting a passing test. Make a prediction. Test the
prediction. Confirm that one deliberate error fails the test. Restore the
correct implementation. The [parallel VMC lesson](07_quantum_monte_carlo/03_parallel_hydrogen_vmc/README.md)
shows how to run a separate checker on a learner file.

## Definition of Done

A chapter is complete when:

- its physics, required equation derivation, and numerical method are
  documented;
- NumPy and PyTorch implementations run through `uv`;
- unit tests pass;
- NumPy and PyTorch agree within a justified tolerance;
- a convergence study is included;
- relevant physical invariants are checked;
- results are compared with analytical or exact reference data when available;
- limitations are documented.

A plausible graph alone does not prove accuracy.

## First Chapter Plan

### Subject

One-dimensional infinite square well using finite differences.

### Learning goals

- Construct a spatial grid.
- Approximate the second derivative.
- Build a Hamiltonian matrix.
- Solve a Hermitian eigenvalue problem.
- Normalize discrete wavefunctions.
- Compare numerical and analytical energies.
- Measure convergence as the grid is refined.
- Learn PyTorch tensors, eigendecomposition, and weighted normalization.

### Required tests

- Hamiltonian is symmetric or Hermitian.
- All computed energies are real and positive.
- Eigenvectors are orthonormal under the chosen discrete inner product.
- The lowest energies follow the analytical `n^2` pattern.
- Energy error decreases when grid spacing decreases.
- NumPy and PyTorch results agree within tolerance.

## Second Chapter Plan

### Subject

One-dimensional quantum harmonic oscillator using finite differences.

### Learning goals

- Add a position-dependent potential to the kinetic matrix.
- Approximate decay at infinity with a finite computational domain.
- Separate grid-discretization error from domain-truncation error.
- Verify energy, parity, normalization, and position expectation values.
- Reproduce the calculation with PyTorch tensors.

### Next step

Solve the finite square well. It introduces bound-state selection, continuum
box states, and matching to a transcendental analytical reference.

## Third Chapter Plan

### Subject

One-dimensional finite square well using finite differences and analytical
matching equations.

### Learning goals

- Distinguish physical potential edges from artificial outer boundaries.
- Select bound states using the continuum threshold.
- Measure probability leakage outside the well.
- Compare eigenvalues with even and odd transcendental equations.
- Recognize grid-alignment error at a discontinuous potential.

## Fourth Chapter Plan

### Subject

Symmetric quartic double-well potential and tunneling splitting.

### Learning goals

- Relate reflection symmetry to eigenstate parity.
- Measure the splitting of the lowest even-odd pair.
- Build approximate localized states from parity eigenstates.
- Study how barrier height changes the splitting.
- Validate a problem without a simple analytical spectrum.

### Next step

Extract a reusable one-dimensional stationary solver. The first four chapters
intentionally repeat the construction so the common interface is now visible.

## Fifth Chapter Plan

### Subject

Reusable stationary solver for general real one-dimensional potentials.

### Learning goals

- Pass the physical potential into a common solver interface.
- Support nonsymmetric finite domains and potentials.
- Validate potential arrays before Hamiltonian construction.
- Check eigenpair residuals as well as orthonormality.
- Verify the interface with a shifted harmonic oscillator.
- Use PyTorch batched eigendecomposition for multiple sampled potentials.
- State the accuracy and scaling limits of dense diagonalization.
- Compare the dense PyTorch solve with NumPy and SciPy sparse diagonalization.

### Next step

Solve the radial hydrogen equation. It introduces the reduced radial
wavefunction, a singular endpoint, and angular-momentum-dependent effective
potentials.

## Sixth Chapter Plan

### Subject

Reduced radial hydrogen equation on a finite half-line.

### Learning goals

- Derive the reduced radial equation using `u(r) = r R(r)`.
- Exclude the singular origin while enforcing `u(0) = 0`.
- Include the centrifugal effective potential for fixed angular momentum.
- Use a sparse tridiagonal Hamiltonian and request only low-energy eigenpairs.
- Verify hydrogenic energies, radial expectation values, and degeneracies.
- Separate radial-spacing error from outer-boundary truncation error.
- Compare the sparse NumPy/SciPy result with dense and batched PyTorch results.

### Next step

On the QMC route, continue with oscillator VMC after the Gaussian variational
exercise. On the full grid route, build a two-dimensional Cartesian solver.

## Seventh Chapter Plan

### Subject

General two-dimensional stationary potentials on a rectangular grid.

### Learning goals

- Store fields with shape `(Ny, Nx)` and document C-order flattening.
- Construct a sparse two-term Kronecker-sum kinetic operator.
- Accept an arbitrary sampled `V(x, y)` without assuming separability.
- Solve a coupled-quartic potential with an `x^2 y^2` interaction.
- Normalize with the area element and calculate 2D observables.
- Use separable oscillator energies only as an analytical validation case.
- Verify a nonseparable problem against a refined numerical reference.
- Compare sparse NumPy with small dense and batched PyTorch calculations.

### Next phase

Begin time evolution with a free Gaussian wave packet. Introduce complex
wavefunctions, unitary propagation, norm conservation, and time-step
convergence before adding external potentials.

## Phase 2, First Chapter Plan

### Subject

Free Gaussian wave-packet evolution.

### Learning goals

- Construct a normalized complex Gaussian initial state.
- Derive its analytical center motion and spreading.
- Implement sparse Crank-Nicolson propagation with a reused factorization.
- Use a dense matrix exponential as a small-system reference.
- Verify norm, energy, reversibility, and second-order time convergence.
- Compare PyTorch matrix exponentials with SciPy sparse exponential action.
- Isolate spatial and boundary error from time-step error.
- Propagate batches of initial momenta with PyTorch.

## Phase 2, Second Chapter Plan

### Subject

Coherent Gaussian wave packet in a harmonic potential.

### Learning goals

- Add a position-dependent potential to the time-evolution Hamiltonian.
- Construct a coherent state with the oscillator ground-state width.
- Verify sinusoidal center motion and constant packet width.
- Check periodic return using global-phase-independent fidelity.
- Separate spatial phase error from time-step error.
- Batch several coherent initial displacements with PyTorch.

### Next step

Study scattering from a potential barrier. Measure reflected and transmitted
probabilities only after the outgoing packets are spatially separated.

## Phase 2, Third Chapter Plan

### Subject

Gaussian-packet scattering from a finite rectangular barrier.

### Learning goals

- Reuse Crank–Nicolson with a real potential and complex packet columns.
- Derive probability current and the exact discrete midpoint continuity check.
- Partition probability into left, near-barrier, and right regions.
- Derive stationary transmission and average it over the incident spectrum.
- Distinguish central, mean, and distributed incident energy.
- Validate limits with independent wavefunction matching.
- Separate grid, time-step, observation-time, and domain effects.
- Use midpoint-aligned barrier edges in controlled grid studies.
- Compare PyTorch batches and single solves with sparse NumPy/SciPy results.

### Next step

Study tunnelling with controlled spectral weight above the barrier, then
introduce split-operator Fourier propagation and its periodic boundaries.

## Phase 2, Fourth Chapter Plan

### Subject

Controlled quantum tunnelling through a smooth Gaussian barrier using FFTs.

### Learning goals

- Derive Gaussian momentum spread and quantify above-barrier incident weight.
- Construct a periodic endpoint-excluded grid and ordered Fourier wave numbers.
- Implement symmetric splitting with `torch.fft` and batched state columns.
- Derive Parseval normalization and calculate spectral energy and high-k mass.
- Compare against a same-grid spectral exponential and periodic sparse CN.
- Separate time, grid, domain, observation-window, and packet-width effects.
- Explain why exact norm conservation can coexist with inaccurate transmission.

### Next step

Extend propagation to two spatial axes with `torch.fft.fft2` and a nonseparable
potential, checking free Gaussian and coupled quadratic analytical dynamics.

## Phase 2, Fifth Chapter Plan

### Subject

Two-dimensional free and coupled harmonic wave packets with FFT propagation.

### Learning goals

- Extend the Schrödinger equation and inner product to two spatial dimensions.
- Use rectangular `(Ny,Nx)` grids and explicit spatial FFT axes for batches.
- Verify anisotropic free Gaussian motion, spreading, and separable products.
- Derive normal modes and coherent-state covariance for a potential with xy coupling.
- Compare exact center, covariance, energy, and full-state dynamics.
- Validate a generic nonseparable potential against a tiny spectral exponential.
- Separate time, spatial-grid, and fixed-spacing domain errors.

### Next phase

Begin spin and few-body systems with a spin-1/2 in a magnetic field. Introduce
Pauli matrices and two-component state vectors before composite Hilbert spaces.

## Phase 3, First Chapter Plan

### Subject

Spin-1/2 in a static uniform magnetic field.

### Learning goals

- Use complex spinors and ordinary discrete inner products without grid weights.
- Derive the Pauli algebra, spin operators, and H=-gamma*S.B with signed gamma.
- Compute Bloch vectors and arbitrary-axis measurement probabilities.
- Derive constant-field spinor evolution and signed Rodrigues precession.
- Compare batched PyTorch matrix exponentials with NumPy eigendecomposition.
- Distinguish global spinor phase, relative phase, and measurement probabilities.
- Study second-order CN time error and accumulated precession error.

### Next chapter

Two coupled spins: tensor products, local operators, exchange interaction, and
correlations. Distinguish a composite state from a batch of independent spins.

## Phase 3, Second Chapter Plan

### Subject

Two spin-1/2 sites with isotropic exchange and local static magnetic fields.

### Learning goals

- Fix a four-state product basis and construct local Kronecker-product operators.
- Distinguish a joint quantum state from an experiment batch.
- Derive the exchange matrix, singlet/triplet spectrum, and exact swap dynamics.
- Check the noninteracting limit against separate single-spin propagators.
- Compute local means, joint probabilities, and connected correlations.
- Use coefficient-matrix factorization to identify nonproduct pure states.
- Derive the unequal-longitudinal-field block and suppressed transfer amplitude.
- Test appropriate spin conservation laws and second-order CN time error.

### Next chapter

Bell states, density matrices, partial traces, and entanglement entropy,
including the distinction between entanglement and classical correlations.

## Phase 3, Third Chapter Plan

### Subject

Bell states, reduced density matrices, and pure-state entanglement entropy.

### Learning goals

- Form normalized pure-state projectors and probability-weighted mixtures.
- Derive partial traces from local measurement expectations and fix subsystem axes.
- Use batched PyTorch contractions with independent NumPy index-loop checks.
- Validate Hermiticity, trace, positivity, purity, and both reduced matrices.
- Distinguish Bell coherence from a separable mixture with identical marginals.
- Compute entropy in bits, handling zero eigenvalues without dropping tiny positive ones.
- Restrict reduced entropy as an entanglement measure to pure joint states.
- Check Schmidt-angle formulas, local-unitary invariance, and exact exchange entropy.
- Separate physical parameter studies from numerical discretization convergence.

### Next chapter

Two particles on a lattice: site bases, exchange symmetry, occupation numbers,
and particle statistics before the small Hubbard system.

## Phase 3, Fourth Chapter Plan

### Subject

Two noninteracting particles on a finite open lattice.

### Learning goals

- Build labeled, symmetric boson, and antisymmetric fermion bases.
- Derive basis dimensions and normalized same-site boson states.
- Project the product Hamiltonian with PyTorch Kronecker products.
- Derive occupation-number hopping factors and fermion operator signs.
- Compare projection with an independent NumPy occupation-basis construction.
- Verify exact pair-sum spectra and two-site pair probabilities.
- Distinguish mean site counts from pair correlations.
- Keep batches separate from particle-coordinate axes.
- Separate physical finite-size scaling from numerical error.

### Next chapter

A small Hubbard system adds interactions. Introduce internal spin orbitals
before allowing opposite-spin fermions on one site.

## Phase 3, Fifth Chapter Plan

### Subject

Spinful Fermi-Hubbard dimer in the one-up, one-down sector.

### Learning goals

- Derive fermion signs from a fixed spin-orbital order.
- Form full Fock operators before projecting number-conserving products.
- Compare PyTorch projection with an independent explicit NumPy matrix.
- Derive the symmetric spectrum, double occupancy, and singlet dynamics.
- Check biased dynamics, batches, and conservation laws.
- Separate large-U exchange approximation error from numerical roundoff.

### Next chapter

Begin Phase 4 with the transverse-field Ising chain. Use bit-string bases and
small-system exact diagonalization before adding larger Hubbard models.

## Phase 4, First Chapter Plan

### Subject

Open transverse-field Ising chain with Pauli normalization.

### Learning goals

- Fix the bit order and build the Hamiltonian with PyTorch bit flips.
- Compare with independent sparse Kronecker-product construction.
- Derive global spin-flip parity and exact sector projection.
- Check zero-field, independent-spin, and two-site limits.
- Validate critical open-chain energies and gaps against exact formulas.
- Measure magnetization and correlations in states with definite parity.
- Separate physical finite-size effects from sparse solver residuals.

### Next chapter

For the optional spin-chain extension, add the Heisenberg model with
fixed-magnetization sectors. The QMC route can proceed independently.

## First QMC chapter: Harmonic-oscillator VMC

This is the first sampling lesson on the semiconductor QMC route.
It follows the Gaussian variational exercise without requiring all Phase 4 models.

- Derive the local energy and exact position moments.
- Implement independent PyTorch and NumPy Metropolis samplers.
- Retain rejections and inspect warm-up sensitivity.
- Estimate errors with block means and inspect block-size stability.
- Compare alpha scans with analytical energies.
- Use off-optimum moments to avoid the zero-variance validation trap.
- Inspect sample-count, proposal-width, and independent-seed studies.

Next, use hydrogen as an atomic benchmark before adding helium interactions.

## Second QMC chapter: Hydrogen VMC

- Use atomic units and a fixed proton with one electron.
- Derive the Cartesian density and its radial volume factor.
- Derive the three-dimensional Laplacian and the electron-proton cusp.
- Implement independent Cartesian PyTorch and NumPy samplers.
- Compare with direct Gamma-radius sampling and radial quadrature.
- Check radial moments and angular isotropy away from the exact state.
- Inspect block errors, sample count, proposal width, and warm-up sensitivity.
- Handle the exact-origin limit without clipping the Coulomb potential.

Next, distribute hydrogen sampling before adding electron interactions.

## Third QMC chapter: Parallel hydrogen VMC

- Keep the Hamiltonian and total work fixed.
- Compare batched PyTorch walkers with scalar PyTorch chains.
- Assign random streams by global chain ID.
- Compare serial NumPy with a process pool and an optional MPI gather.
- Form blocks within a chain. Check each chain ID exactly once.
- Detect a false reduction in uncertainty from duplicate trajectories.
- Measure startup, speedup, efficiency and effective samples per second.
- Verify the learner's files independently of the supplied solutions.

Next, add helium VMC. Keep both electron positions in each walker.
Derive the spin-singlet symmetry and include the electron repulsion.
