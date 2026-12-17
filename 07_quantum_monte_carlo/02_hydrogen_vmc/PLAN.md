# Hydrogen VMC plan

1. Derive the three-dimensional exponential trial state in atomic units.
2. Distinguish Cartesian probability density from radial probability density.
3. Derive local energy, radial moments, energy variance, and the nuclear cusp.
4. Implement independent Cartesian Metropolis samplers in PyTorch and NumPy.
5. Compare sampling with exact radial moments and independent Gamma draws.
6. Study block size, sample count, proposal width, and warm-up sensitivity.
7. Add starters, validation results, and course links.

Use a fixed proton and one electron. Sample full three-dimensional positions.
Keep rejected moves. Use a nonzero initial position and reject local-energy
evaluation at the exact origin for a non-cusp trial state. Do not clip radii.
Use the analytic limiting energy for the exact state. Keep CPU as the default.

Run the full suite, static checks, examples, and report generator before delivery.
Do not commit or merge without confirmation.
