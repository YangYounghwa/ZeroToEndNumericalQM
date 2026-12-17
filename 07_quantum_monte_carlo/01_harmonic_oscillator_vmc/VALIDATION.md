# Oscillator VMC validation

CPU; NumPy 2.5.2; PyTorch 2.13.0+cpu.

All uncertainties are estimated one-standard-error values.
Seeds are fixed. Statistical agreement is not a proof of convergence.
No finite grid or box is used.

## Alpha scan and backend comparison

N = 32768; warm-up = 2048; proposal width = 1; block size = 256.
NumPy seed = 42; PyTorch seed = 43. Streams are independent.

| alpha | backend | energy | SE | exact | x^2 | exact x^2 | acceptance |
|---|---|---|---|---|---|---|---|
| 0.5 | NumPy | 0.6267905 | 0.0067525 | 0.6250000 | 1.004775 | 1.000000 | 0.704 |
| 0.5 | PyTorch | 0.6210737 | 0.0070999 | 0.6250000 | 0.989530 | 1.000000 | 0.709 |
| 0.8 | NumPy | 0.5131078 | 0.0018469 | 0.5125000 | 0.628377 | 0.625000 | 0.640 |
| 0.8 | PyTorch | 0.5087493 | 0.0018116 | 0.5125000 | 0.604163 | 0.625000 | 0.646 |
| 1.0 | NumPy | 0.5000000 | 0.0000000 | 0.5000000 | 0.498496 | 0.500000 | 0.606 |
| 1.0 | PyTorch | 0.5000000 | 0.0000000 | 0.5000000 | 0.484814 | 0.500000 | 0.613 |
| 1.5 | NumPy | 0.5394599 | 0.0034897 | 0.5416667 | 0.336864 | 0.333333 | 0.545 |
| 1.5 | PyTorch | 0.5484954 | 0.0031911 | 0.5416667 | 0.322407 | 0.333333 | 0.549 |
| 2.0 | NumPy | 0.6137290 | 0.0059965 | 0.6250000 | 0.257514 | 0.250000 | 0.499 |
| 2.0 | PyTorch | 0.6275576 | 0.0063808 | 0.6250000 | 0.248295 | 0.250000 | 0.504 |

Both backends agree with the exact energies and each other
within five estimated standard errors. Alpha = 1 is a deterministic
energy check only. Position-moment tests check the sampler separately.

## Block size

One NumPy chain: alpha = 0.5, N = 32768, seed = 91.

| block length | blocks | energy SE | naive SE | effective samples |
|---|---|---|---|---|
| 1 | 32768 | 0.0028549 | 0.0028549 | 32768.0 |
| 8 | 4096 | 0.0058178 | 0.0028549 | 7890.9 |
| 32 | 1024 | 0.0069068 | 0.0028549 | 5598.8 |
| 128 | 256 | 0.0072490 | 0.0028549 | 5082.7 |
| 256 | 128 | 0.0067400 | 0.0028549 | 5879.3 |
| 512 | 64 | 0.0060611 | 0.0028549 | 7270.1 |
| 1024 | 32 | 0.0062292 | 0.0028549 | 6883.0 |

Block length 1 treats correlated values as independent.
Inspect the larger blocks for a stable error scale. Very large blocks
leave few block means, so the estimated error itself becomes noisy.

## Sample count across independent seeds

NumPy; alpha = 0.5; proposal width = 1; warm-up = 2048; block length = 128.
Each row uses seeds 100 through 115. RMSE includes observed bias.

| N | mean energy | RMSE vs exact | RMS reported SE | coverage within 2 SE |
|---|---|---|---|---|
| 2048 | 0.6204272 | 0.0260484 | 0.0274982 | 15/16 |
| 8192 | 0.6304804 | 0.0154139 | 0.0154911 | 16/16 |
| 32768 | 0.6254996 | 0.0080013 | 0.0074236 | 15/16 |

Sixteen runs give only a coarse uncertainty calibration.
An individual error need not decrease with sample count.

## Proposal width

NumPy; alpha = 0.5; N = 32768; warm-up = 2048; seed = 37.

| width | acceptance | x^2 | energy | SE (128) | SE (512) |
|---|---|---|---|---|---|
| 0.1 | 0.967 | 1.132915 | 0.6748430 | 0.0380083 | 0.0588788 |
| 1.0 | 0.707 | 0.992542 | 0.6222032 | 0.0067489 | 0.0071775 |
| 5.0 | 0.240 | 0.990858 | 0.6215718 | 0.0078454 | 0.0078520 |

High acceptance can coexist with poor mixing. The small-width
case needs longer blocks and longer runs before trusting its error bar.

## Initial position

NumPy; alpha = 0.5; N = 32768; width = 1; warm-up = 2048.

| start | seed | mean x | x^2 | energy | SE (256) |
|---|---|---|---|---|---|
| -8.0 | 61 | 0.005227 | 1.001235 | 0.6254631 | 0.0074838 |
| 0.0 | 62 | -0.025847 | 0.994096 | 0.6227861 | 0.0071445 |
| 8.0 | 63 | -0.008379 | 1.010562 | 0.6289607 | 0.0079633 |

These starts probe warm-up sensitivity for this simple density.
They do not establish a general warm-up length for other problems.

## Limits

The alpha scan includes the known exact minimum. It is not an optimizer.
The Gaussian density is unimodal. This example does not test barriers,
fermion nodes, electron correlation, Coulomb cusps, or periodic solids.
Block errors are estimates. No automatic plateau detector is used.
A deterministic local-energy result cannot validate a probability sampler.
CUDA is optional and must be tested separately when available.
