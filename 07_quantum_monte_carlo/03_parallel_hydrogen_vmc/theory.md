# One hydrogen atom, several independent chains

## What stays fixed

Use atomic units. Fix the proton at the origin. The electron has three
Cartesian coordinates. Write its distance from the proton as $r$.
The Hamiltonian and trial state from [Chapter 2](../02_hydrogen_vmc/theory.md) are

$$
H=-\frac12\nabla^2-\frac1r,\qquad
\psi_\alpha(\mathbf x)=e^{-\alpha r},\qquad \alpha>0.
$$

One walker holds one configuration $\mathbf x$. Each walker follows a Markov
chain with target density $p(\mathbf x)=\alpha^3 e^{-2\alpha r}/\pi$.
The radial measure gives $P(r)=4\alpha^3r^2e^{-2\alpha r}$. Integrating this
density gives $\langle r\rangle=3/(2\alpha)$ and $\langle 1/r\rangle=\alpha$.

For $r>0$, the radial Laplacian gives
$\nabla^2\psi_\alpha/\psi_\alpha=\alpha^2-2\alpha/r$. Therefore

$$
E_L=-\frac{\alpha^2}{2}+\frac{\alpha-1}{r},\qquad
E(\alpha)=\langle E_L\rangle=\frac{\alpha^2}{2}-\alpha.
$$

At $\alpha=0.7$, the exact trial energy is $-0.455$ hartree. The ground
energy is $-0.5$ hartree. The difference of $0.045$ hartree is a trial-state
error. More samples can reduce statistical error. They cannot change the
trial state. At $\alpha=1$ use the limiting local energy $-0.5$ everywhere.
A broken sampler can still give this energy. Check the radius too.

## Why the chains can run independently

Keep $\alpha$ and the proposal width fixed. Give every chain its own stream
of random draws. For $C$ chains the joint target factorizes as

$$
\Pi(\mathbf x_0,\ldots,\mathbf x_{C-1})
=\prod_{c=0}^{C-1}p(\mathbf x_c).
$$

A symmetric Gaussian proposal from $\mathbf x$ to $\mathbf y$ has acceptance
probability $\min(1,\exp[-2\alpha(|\mathbf y|-|\mathbf x|)])$.
The forward and reverse probability fluxes agree because both contain the
smaller of the two target densities times the same proposal density. Thus
each update preserves its target. Independent updates preserve the product.

The next proposal in a chain starts at the position after the previous
decision. A rejection repeats that position. Different chains can advance at
the same time. Splitting one path into arbitrary time intervals and starting
each interval at the initial position changes the experiment. Each new
chain also needs its own warm-up.

## How to pool uncertainty

Let each chain retain $N$ measurements after warm-up. Form $B=N/b$ blocks
of length $b$ inside each chain. Let $m_{cj}$ be the block mean of a scalar
observable. With $K=CB$ equal-sized blocks,

$$
\bar m=\frac1K\sum_{c,j}m_{cj},\qquad
\widehat{\mathrm{SE}}^2=\frac{\sum_{c,j}(m_{cj}-\bar m)^2}{K(K-1)}.
$$

The formula treats block means as approximately independent. Inspect several
block lengths. Too few steps per block leave correlation. Too few blocks make
the variance estimate noisy. Warm-up bias remains outside this error bar.

If $C$ chain means have variance $v$ and equal pairwise correlation $\rho$,
the variance of their average follows by expanding the covariance sum.

$$
\operatorname{Var}(\bar E)=\frac{Cv+C(C-1)\rho v}{C^2}
=\frac vC[1+(C-1)\rho].
$$

For independent chains, $\rho=0$. Four chains of equal length halve the
standard error relative to one such chain. They also cost four times the
sampling work. For four copies, $\rho=1$. The true uncertainty stays the
same. An estimator that assumes independence will report a false improvement.

## Effective sample size

Let $\bar E_c$ be a chain mean and $M_{2,c}=\sum_t(E_{ct}-\bar E_c)^2$.
Expand each deviation around its chain mean. The cross term vanishes because
the deviations in one chain sum to zero. The pooled sample variance is

$$
s_E^2=\frac{\sum_c M_{2,c}+N\sum_c(\bar E_c-\bar E)^2}{CN-1}.
$$

Estimate the energy effective sample size as $s_E^2/\widehat{\mathrm{SE}}^2$.
Mark it undefined if either quantity is zero. The estimate depends on the
observable and on the block length. Repeating identical work for timing
does not add any effective samples.

The next physical problem changes the configuration. A helium walker holds
both electrons. Their repulsion couples the electron coordinates inside that
walker. Separate walkers can still sample a fixed trial state independently.
