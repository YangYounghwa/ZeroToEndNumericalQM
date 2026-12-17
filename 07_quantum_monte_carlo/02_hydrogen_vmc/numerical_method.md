# Three-dimensional sampling and checks

## Cartesian Metropolis sampling

Propose y = x + s z, where z has three independent standard normal components.
The scalar s is the proposal width in bohr. The proposal is symmetric.
Accept with probability

\[
A=\min\left(1,e^{-2\alpha(|\mathbf y|-|\mathbf x|)}\right).
\]

Compare log(u) with min(0, -2 alpha (|y| - |x|)). Draw u = 1 - v with
v uniform on [0,1), so the code does not evaluate log(0).
Cache the current radius. Update it only when the position moves.

Discard warm-up before storing production positions. Retain a position for
every production step, including a rejected move. Count acceptance over
production only. Use local seeded generators. NumPy and PyTorch do not share
the same random stream for the same seed.

The position history has shape (N, 3). Radii and local energies have shape (N,).
Do not flatten coordinates into a time series. The three coordinates are parts
of one configuration, not three independent energy samples.

## Independent reference sampler

The exact radial density is Gamma with shape 3 and scale 1/(2 alpha).
Draw a radius from this distribution. Draw cos(theta) uniformly from [-1,1]
and phi uniformly from [0,2 pi). Form the Cartesian position from these angles.
Sampling theta uniformly would give the wrong angular density.

These direct draws are independent. Use their ordinary standard error.
They provide a reference for this special trial family. The Cartesian Metropolis
method remains the learning target because direct sampling is not generally
available for interacting electronic wavefunctions.

## Block estimates

Use the same nonoverlapping-block method as the oscillator lesson. Each block
contains b consecutive scalar observables. Require at least 16 complete blocks.
Estimate the standard error as the sample standard deviation of block means
divided by sqrt(number of blocks). A minimum block count is not proof of mixing.
Increase block length until the error scale is reasonably stable. Extend the
run if no stable region appears. Do not discard large local energies near the
nucleus merely because they increase the error bar.

The analysis also reports the naive error and N_eff = sample variance / SE^2.
N_eff is observable-dependent. It is undefined for constant data. At alpha = 1,
energy is constant even for a wrong sampler, so inspect radial and angular moments.
Use alpha = 0.7 and 1.3 to check the nonconstant local energy.

## Validation studies

- Compare alpha scans with E = alpha^2/2 - alpha and the exact radial moments.
- Compare both backends within combined statistical uncertainty.
- Check the Cartesian Laplacian with autograd away from the origin.
- Check radial integrals with deterministic quadrature.
- Compare the independent Gamma sampler with analytical moments.
- Compare block lengths at fixed chain length.
- Compare sample counts across independent seeds.
- Compare proposal widths and near/far starting positions.
- Probe the origin limit separately from random sampling.

The expected sampling-error scale is N^(-1/2) once mixing is adequate.
Individual errors need not decrease monotonically. Standard-error multiples
are regression tolerances, not guaranteed confidence bounds for finite runs.
The singular non-cusp local energy makes small-sample Gaussian error assumptions
less reliable than for a bounded estimator.

## Cost and limits

Time and storage scale as O(N + warmup). This implementation stores all
production coordinates and pre-draws proposals. It uses float64. No grid,
outer boundary, time step, pseudopotential, or radial cutoff is introduced.
Proposal width affects mixing, not the target distribution.

Use CPU by default. GPU execution is supported, but sequential scalar updates
usually do not benefit from a GPU. Extreme floating-point inputs are outside
the demonstrated range. Keep trial exponents and proposals near atomic scales.
This lesson has no fermion sign problem because it has only one electron.
