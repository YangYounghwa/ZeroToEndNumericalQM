# Hydrogen variational Monte Carlo

## Model and units

Place a fixed proton at the origin. Treat one nonrelativistic electron.
Ignore proton recoil, relativistic corrections, and spin-dependent interactions.
Spin does not affect this spatial ground-state calculation.

Use atomic units: hbar = m_e = e^2/(4 pi epsilon_0) = 1.
Lengths are in bohr. Energies are in hartree.
The Hamiltonian and trial state are

\[
H=-\frac12\nabla^2-\frac1r,\qquad
\psi_\alpha(\mathbf r)=e^{-\alpha r},\qquad
r=|\mathbf r|,\quad \alpha>0.
\]

The domain is all of three-dimensional space. The state decays at infinity.
There is no outer box or spatial grid. The exact ground energy in this fixed-proton
model is -1/2 hartree. The trial state at alpha = 1 is the exact 1s spatial state.

## Cartesian density and radial density

Normalize with the volume element d^3r = r^2 sin(theta) dr dtheta dphi:

\[
\int e^{-2\alpha r}d^3r
=4\pi\int_0^\infty r^2e^{-2\alpha r}dr=\frac{\pi}{\alpha^3}.
\]

Thus the density per unit volume and the density per unit radius are different:

\[
p(\mathbf r)=\frac{\alpha^3}{\pi}e^{-2\alpha r},\qquad
P(r)=4\alpha^3r^2e^{-2\alpha r},\quad r\ge0.
\]

The Cartesian density is largest at the origin. The radial density is zero
there and has its maximum at r = 1/alpha. More volume is available in shells
at larger radius. Our sampler moves Cartesian positions, so its acceptance
ratio uses p, without an extra r^2 factor. The volume factor appears naturally
when Cartesian samples are grouped by radius. A direct radial sampler would
need to target P instead.

Using the integral of r^n exp(-2 alpha r) gives

\[
\langle r^k\rangle=\frac{\Gamma(k+3)}{2(2\alpha)^k},\quad k>-3.
\]

In particular,

\[
\langle r\rangle=\frac3{2\alpha},\quad
\langle r^2\rangle=\frac3{\alpha^2},\quad
\langle 1/r\rangle=\alpha,\quad
\langle 1/r^2\rangle=2\alpha^2.
\]

Spherical symmetry gives zero mean for each Cartesian coordinate and
< x^2 > = < y^2 > = < z^2 > = 1/alpha^2.

## Local energy and the nuclear cusp

For a radial function away from r = 0,

\[
\nabla^2\psi=\psi''+\frac2r\psi'
=\left(\alpha^2-\frac{2\alpha}{r}\right)\psi.
\]

The term 2 psi'/r is essential. A one-dimensional second derivative is not
the three-dimensional Laplacian. Substitution gives

\[
E_L(r)=-\frac{\alpha^2}{2}+\frac{\alpha-1}{r}.
\]

The expectation and variance are

\[
E(\alpha)=\frac{\alpha^2}{2}-\alpha
=-\frac12+\frac{(\alpha-1)^2}{2},\qquad
\operatorname{Var}(E_L)=\alpha^2(\alpha-1)^2.
\]

The minimum occurs at alpha = 1. A noisy sample mean can fall below the exact
ground energy. The variational bound applies to the exact expectation value.

For this spherical state, cancellation of the Coulomb singularity requires
psi'(0)/psi(0) = -1. This is the electron-proton cusp condition. At alpha = 1,
the singular kinetic and potential terms cancel in their sum. Evaluate the
simplified local energy as -1/2, including its limiting value at the origin.
Do not compute infinity minus infinity numerically.

At alpha != 1, the local energy diverges at the origin. Its mean and variance
remain finite because P(r) behaves as r^2 there. Its fourth moment diverges.
Rare close approaches can therefore make variance estimates unstable. Also,
1/r^2 has a finite mean but infinite variance under this trial density.
Do not use ordinary finite-variance error estimates to validate that observable.
Use deterministic integration for its mean in this lesson.

The implementation rejects exact-origin local-energy evaluation when alpha != 1.
It does not clip radii or soften the Coulomb potential. The exact origin has
zero probability under the continuous target. Start the chain away from it.

The cusp condition extends to electronic trial states. See the primary
[QMCPACK trial-wavefunction documentation](https://qmcpack.readthedocs.io/en/develop/intro_wavefunction.html).
For a fixed nucleus of charge Z, the spherical cusp slope is -Z. This chapter
uses Z = 1 only.

## Connection to earlier and later lessons

The [radial hydrogen chapter](../../01_stationary_one_particle/06_radial_hydrogen/README.md)
solves a reduced radial differential equation for u(r) = r R(r).
Here we sample the full spatial density. Do not confuse u with the 3D wavefunction.

Hydrogen has no electron-electron interaction. It tests Coulomb physics and
three-dimensional sampling before helium. The
[next chapter](../03_parallel_hydrogen_vmc/README.md) keeps the same physics
and advances independent walkers. The later helium calculation adds -2/r
for each electron, their mutual 1/r12 repulsion and spin-singlet symmetry.
