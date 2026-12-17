# Quantum Monte Carlo

Start with [harmonic-oscillator VMC](01_harmonic_oscillator_vmc/README.md).
It combines random sampling, Metropolis moves, local energy, and statistical errors.
Only the basic oscillator and variational principle are prerequisites.

The course targets distributed simulations of semiconductor electronic structure.
Use a one-electron benchmark to validate parallel sampling before introducing
electron interactions. Later lessons will cover helium, many-electron trial
states and periodic solids.
DMC needs imaginary-time projection and a separate treatment of its biases.
AFQMC is a later alternative branch. Tensor networks are not a prerequisite.

## Available chapters

1. [Harmonic-oscillator VMC](01_harmonic_oscillator_vmc/README.md) introduces Metropolis sampling and block errors.
2. [Hydrogen VMC](02_hydrogen_vmc/README.md) tests the Cartesian density and the nuclear cusp.
3. [Parallel hydrogen VMC](03_parallel_hydrogen_vmc/README.md) distributes fixed chains across CPU workers and MPI ranks.

Use the [learner checker](03_parallel_hydrogen_vmc/check_learner.py) in Chapter 3
to compare your own PyTorch batch and NumPy pool with Chapter 2. See the
[validation report](03_parallel_hydrogen_vmc/VALIDATION.md) for the
repeated-stream experiment and a fixed-work timing study.

The next chapter to build is interacting helium VMC.
