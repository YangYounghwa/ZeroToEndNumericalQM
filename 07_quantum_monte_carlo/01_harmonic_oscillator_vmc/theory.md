# Harmonic-oscillator variational Monte Carlo

## Physical system and units

Consider one particle on the full real line in a harmonic potential.
Set length in units of sqrt(hbar/(m omega)) and energy in units of hbar omega.
Then

\[
H=-\frac12\frac{d^2}{dx^2}+\frac{x^2}{2}.
\]

The wavefunction must decay as x tends to either infinity. There is no finite
box or grid in this calculation. The exact ground energy is 1/2.
The trial state is real and positive:

\[
\psi_\alpha(x)=e^{-\alpha x^2/2},\qquad \alpha>0.
\]

Alpha controls the width. It is not a time step. The missing normalization
factor cancels in the energy ratio and the Metropolis acceptance ratio.
Using the Gaussian integral gives the normalized probability density

\[
p_\alpha(x)=\sqrt{\frac{\alpha}{\pi}}e^{-\alpha x^2},\quad
\langle x\rangle=0,\quad \langle x^2\rangle=\frac1{2\alpha},\quad
\langle x^4\rangle=\frac3{4\alpha^2}.
\]

Differentiate the Gaussian integral with respect to alpha to obtain these
moments. Notice that the probability exponent is twice the wavefunction exponent.

## Local energy

The derivatives are psi' = -alpha x psi and
psi'' = (alpha^2 x^2 - alpha) psi. Thus

\[
E_L(x)=\frac{H\psi_\alpha(x)}{\psi_\alpha(x)}
=\frac\alpha2+\frac{1-\alpha^2}{2}x^2.
\]

The local energy depends on position. It is an estimator, not a new potential.
The variational energy is

\[
E(\alpha)=\frac{\int\psi_\alpha H\psi_\alpha\,dx}
{\int |\psi_\alpha|^2\,dx}
=\int p_\alpha(x)E_L(x)\,dx
=\frac14\left(\alpha+\frac1\alpha\right).
\]

For samples from p, estimate this integral by the sample mean of E_L.
No grid-spacing weight is needed. Sampling from psi instead of |psi|^2 gives
the wrong integral.

Since alpha + 1/alpha >= 2, the exact trial energy is at least 1/2.
Its derivative is (1 - 1/alpha^2)/4, so its minimum occurs at alpha = 1.
A finite Monte Carlo estimate can lie below 1/2. Statistical noise does not
obey the variational bound sample by sample.

The exact local-energy variance follows from the second and fourth moments:

\[
\operatorname{Var}(E_L)=\frac{(1-\alpha^2)^2}{8\alpha^2}.
\]

At alpha = 1, E_L is exactly 1/2 at every position. Its variance vanishes.
This is the zero-variance property of an exact eigenstate. Any eigenstate has
constant local energy where it is nonzero; zero variance alone does not select
the ground state in a general problem. Here the Gaussian family contains the
ground state.

## Why this is a step toward electronic QMC

Replace x by all electron coordinates R in a later chapter. The energy still
has the form of an average of (H psi)/psi over |psi|^2. Exchange symmetry and
Coulomb interactions make the trial state and its derivatives harder to build.
This chapter isolates sampling and uncertainty before those additions.

The [earlier Gaussian exercise](../../01_stationary_one_particle/02_harmonic_oscillator/solutions/harmonic_oscillator_variational.py)
minimizes the analytical energy with autograd. Here we estimate that same energy
from samples. The alpha scan is not yet a stochastic gradient optimizer.

For a later materials workflow, see the primary
[QMCPACK QMC basics tutorial](https://qmcpack.readthedocs.io/en/develop/lab_qmc_basics.html).
It introduces trial-state optimization and DMC checks in an electronic calculation.
