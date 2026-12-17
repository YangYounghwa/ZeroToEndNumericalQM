# Sampling and uncertainty

## Metropolis algorithm

Use a Gaussian proposal y = x + s z, where z is a standard normal draw.
The positive parameter s is `proposal_width`. The proposal is symmetric, so
its forward and reverse factors cancel in the Metropolis-Hastings ratio.

\[
A(x\to y)=\min(1,e^{-\alpha(y^2-x^2)}).
\]

Compare log(u) with min(0, -alpha(y^2-x^2)). Logarithms avoid exponentiating
a very small density. Use u = 1 - r with r uniform on [0,1) to avoid log(0).
This rule satisfies detailed balance for p_alpha.

1. Choose alpha and a starting position.
2. Draw a proposed displacement and a uniform number.
3. Accept or reject the proposal with the logarithmic rule.
4. Store the current position after every production step.
5. Evaluate local energies on the stored positions.

Discard a fixed initial warm-up period before production. A rejected move
must produce a repeated stored position. Keeping only accepted moves changes
the stationary distribution. Acceptance is counted over production moves only.
There is no thinning and no proposal adaptation in this lesson.

Small proposals can give high acceptance but slow exploration. Large proposals
can give many rejections. Acceptance alone is not a convergence test. Compare
moments, time histories, different starts, and uncertainty at several block sizes.
The default start is zero, not a draw from the stationary distribution.

## Correlated errors

For N independent local energies, the standard error is sqrt(s_E^2/N).
A Markov chain generally has correlated samples. Its asymptotic error is

\[
\operatorname{SE}(\bar E)^2\simeq\frac{\sigma_E^2}{N}g,
\qquad g=1+2\sum_{k=1}^\infty\rho_E(k),\qquad N_{\rm eff}=N/g.
\]

Here rho_E is the normalized autocorrelation of the energy estimator at lag k.
Effective sample size depends on the observable. It is not an extra sample count.

Split the series into B consecutive blocks of length b, with N = Bb.
Let m_j be the mean of block j. Estimate

\[
\widehat{\operatorname{SE}}=\sqrt{
\frac{1}{B(B-1)}\sum_{j=1}^B(m_j-\bar E)^2}.
\]

This estimate is useful when block means are approximately independent.
Increase b until the estimated error is reasonably stable. Retain enough blocks
to estimate their variance. The implementation requires at least 16 blocks and
exact divisibility. This guard is not proof of independence. If no plateau is
visible, run a longer chain. Warm-up bias is not included in the error bar.

The code also reports the naive independent-sample error and the diagnostic
N_eff = s_E^2 / SE^2. It does not clamp N_eff to N. Noise or negative correlation
can produce a larger value. For constant data, N_eff is undefined and is `None`.
A frozen chain can also have zero sample variance. Zero measured error is not
proof that the sampler explored the density.

## Controlled studies

- Scan alpha away from 1 to test energies and probability moments.
- Compare NumPy and PyTorch statistically, not position by position.
- Increase block length at fixed chain length to inspect error stability.
- Increase sample count over several seeds to inspect aggregate error reduction.
- Compare proposal widths at fixed sample count to expose poor mixing.
- Compare starts at -8, 0, and 8 after the same warm-up.

At fixed mixing, errors typically scale as N^(-1/2). An individual error need
not decrease monotonically. A five-standard-error check is a broad regression
check, not a mathematical guarantee. Deterministic identities provide separate
checks. The report uses fixed seeds for reproducibility.

Time and storage are O(N + warmup). The samplers pre-draw random values and
store one chain. GPU support is an API exercise; sequential scalar updates
usually make this example a poor GPU workload. There is no spatial grid error
or imaginary-time-step error. The proposal width changes mixing, not the
stationary target. The remaining errors include sampling error, warm-up bias,
trial-state error, and floating-point error. Extreme floating-point inputs are
outside the numerical range demonstrated in this lesson.
