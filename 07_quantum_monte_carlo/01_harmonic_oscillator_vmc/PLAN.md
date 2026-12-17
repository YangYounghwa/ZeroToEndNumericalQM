# Harmonic-oscillator VMC plan

1. Derive the Gaussian density, local energy, and exact moments.
2. Implement separate PyTorch and NumPy Metropolis samplers.
3. Retain rejected moves and discard a fixed warm-up period.
4. Estimate uncertainty with nonoverlapping block means.
5. Check moments away from alpha = 1 and compare independent backends.
6. Study block size, sample count, proposal width, and initial position.
7. Add starters, a generated validation report, and course links.

Use float64 and local random generators. Default to CPU. Allow explicit
PyTorch device selection. Use an alpha scan before stochastic optimization.
Do not differentiate through accept/reject decisions.

Completion requires analytical checks, statistical checks, and project
quality checks. This chapter does not implement many-electron physics or DMC.
