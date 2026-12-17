# Hydrogen VMC validation

CPU; NumPy 2.5.2; PyTorch 2.13.0+cpu.

Fixed proton; atomic units; no radial cutoff or spatial grid.
SE denotes an estimated standard error. Seeds are fixed.

## Alpha scan and independent references

N = 32768; warm-up = 4096; proposal width = 1; block length = 256.
Seeds: NumPy 42, PyTorch 43, independent direct sampler 44.
The direct sampler uses block length 1 because its draws are independent.

| alpha | method | energy | SE | exact | mean r | exact r | acceptance |
|---|---|---|---|---|---|---|---|
| 0.7 | NumPy | -0.4532472 | 0.0041122 | -0.4550000 | 2.178628 | 2.142857 | 0.530 |
| 0.7 | PyTorch | -0.4492454 | 0.0036256 | -0.4550000 | 2.155512 | 2.142857 | 0.535 |
| 0.7 | direct | -0.4573124 | 0.0014532 | -0.4550000 | 2.140105 | 2.142857 | 1.000 |
| 1.0 | NumPy | -0.5000000 | 0.0000000 | -0.5000000 | 1.476492 | 1.500000 | 0.396 |
| 1.0 | PyTorch | -0.5000000 | 0.0000000 | -0.5000000 | 1.503346 | 1.500000 | 0.400 |
| 1.0 | direct | -0.5000000 | 0.0000000 | -0.5000000 | 1.498074 | 1.500000 | 1.000 |
| 1.3 | NumPy | -0.4439576 | 0.0110435 | -0.4550000 | 1.133935 | 1.153846 | 0.299 |
| 1.3 | PyTorch | -0.4533935 | 0.0101222 | -0.4550000 | 1.150200 | 1.153846 | 0.301 |
| 1.3 | direct | -0.4507055 | 0.0026987 | -0.4550000 | 1.152364 | 1.153846 | 1.000 |

All energies agree with the exact expectation within six estimated
standard errors. The independent methods agree within six combined SE.
At alpha = 1 this energy check is trivial. The position tests are essential.
Direct sampling is a special benchmark, not a general electronic algorithm.

## Radial and angular observables

NumPy; alpha = 0.7; N = 32768; seed = 71; block length = 256.

| observable | estimate | SE | exact |
|---|---|---|---|
| r | 2.1286545 | 0.0281883 | 2.1428571 |
| r^2 | 5.9997313 | 0.1720594 | 6.1224490 |
| 1/r | 0.6959384 | 0.0105943 | 0.7000000 |
| x/r | -0.0005075 | 0.0118969 | 0.0000000 |
| (z/r)^2 | 0.3277271 | 0.0045158 | 0.3333333 |

## Block length

Same NumPy chain as the moment table; local-energy observable.

| block length | blocks | SE | naive SE | effective samples |
|---|---|---|---|---|
| 1 | 32768 | 0.0009844 | 0.0009844 | 32768.0 |
| 8 | 4096 | 0.0022395 | 0.0009844 | 6330.6 |
| 32 | 1024 | 0.0030596 | 0.0009844 | 3391.8 |
| 128 | 256 | 0.0034803 | 0.0009844 | 2621.3 |
| 256 | 128 | 0.0031783 | 0.0009844 | 3143.2 |
| 512 | 64 | 0.0033236 | 0.0009844 | 2874.4 |
| 1024 | 32 | 0.0038324 | 0.0009844 | 2161.8 |

Long blocks reduce residual correlation but leave fewer block means.
Inspect the error scale; a minimum block count alone is insufficient.

## Sample count

NumPy; alpha = 0.7; width = 1; warm-up = 4096; block length = 128.
Each row uses seeds 100 through 115.

| N | mean energy | RMSE vs exact | RMS reported SE | within 2 SE |
|---|---|---|---|---|
| 2048 | -0.4537528 | 0.0169346 | 0.0139134 | 14/16 |
| 8192 | -0.4538710 | 0.0060909 | 0.0078962 | 16/16 |
| 32768 | -0.4538622 | 0.0042188 | 0.0037493 | 15/16 |

Sixteen runs give a coarse check, not a precise coverage measurement.
Close nuclear approaches produce non-Gaussian energy tails.

## Proposal width

NumPy; alpha = 0.7; N = 32768; warm-up = 4096; seed = 37.

| width | acceptance | mean r | energy | SE (128) | SE (512) |
|---|---|---|---|---|---|
| 0.1 | 0.943 | 2.275756 | -0.4437365 | 0.0088992 | 0.0127401 |
| 1.0 | 0.527 | 2.132729 | -0.4595093 | 0.0041314 | 0.0048801 |
| 5.0 | 0.055 | 2.136232 | -0.4420627 | 0.0067813 | 0.0086115 |

High acceptance alone does not establish adequate exploration.
The small-width case may require longer runs and longer blocks.

## Starting position and warm-up

NumPy; alpha = 0.7; N = 32768; width = 1; block length = 256.
Starts lie on the x axis. Compare warm-up lengths using the same seed.

| start x | warm-up | seed | mean r | energy | SE |
|---|---|---|---|---|---|
| 0.01 | 0 | 61 | 2.163937 | -0.4664858 | 0.0093865 |
| 0.01 | 4096 | 61 | 2.169936 | -0.4571838 | 0.0050290 |
| 1.0 | 0 | 62 | 2.116464 | -0.4575140 | 0.0036230 |
| 1.0 | 4096 | 62 | 2.155164 | -0.4536432 | 0.0044876 |
| 12.0 | 0 | 63 | 2.138172 | -0.4535805 | 0.0033005 |
| 12.0 | 4096 | 63 | 2.122572 | -0.4526271 | 0.0035550 |

The pre-drawn random arrays change with run length; these are not
paired continuations of one trajectory. This is a sensitivity check.
The error bars do not account for initialization bias.

## Nuclear limit

| r | local energy (alpha=0.7) | local energy (alpha=1) |
|---|---|---|
| 1 | -0.545000 | -0.500000 |
| 0.1 | -3.245000 | -0.500000 |
| 0.001 | -300.245000 | -0.500000 |
| 1e-06 | -300000.245000 | -0.500000 |

No radius clipping is used. Non-cusp local energy diverges, but its
expectation and variance are finite under the radial probability measure.
Its fourth moment diverges. Do not interpret a smooth variance estimate
from a short chain as a reliable convergence certificate.

## Limits

This is a one-electron calculation with a fixed proton. It omits recoil,
relativistic terms, electron repulsion, and periodic solid-state physics.
The alpha scan includes the exact state; it is not a stochastic optimizer.
Block independence needs inspection. CUDA needs a separate available device.
