# Coding hints

Use one position array of shape `(num_samples,)`. Use float64.
Use a local random generator so other code does not change the random stream.
The same seed does not give the same stream in NumPy and PyTorch.

Start with the local-energy function. Compare its output at x = 0, 1, and -1
with hand calculations. Then implement one Metropolis step.

```text
x = initial position
for each warm-up or production step:
    propose y from a Gaussian centered at x
    compute log target ratio
    accept if log uniform is smaller than the capped log ratio
    if this is a production step:
        store x, even when the move was rejected
```

Use `torch.where` for the accepted state. Use `torch.no_grad` for sampling.
Keep tensors on the selected device. Convert to CPU NumPy only at the explicit
analysis boundary. The shared `vmc_statistics.py` performs report calculations.
Independent samplers and exact identities test more than backend agreement alone.

For blocks, reshape a length-N series to `(B, b)`. Average along the second axis.
Use sample variance with `ddof=1`. Do not use the standard deviation of individual
energies as the standard error of their mean.

Do not start validation at alpha = 1. At that value the energy is always 1/2,
even for the wrong positions. Check x^2 and x^4 at alpha = 0.5 and 2 first.
Use a scan over alpha before trying stochastic optimization. Ordinary autograd
through accepted sample paths does not supply the VMC energy gradient.
