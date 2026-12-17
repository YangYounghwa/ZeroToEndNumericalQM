# Parallel hydrogen VMC validation

Windows AMD64, Python 3.14.2, NumPy 2.5.2, PyTorch 2.13.0+cpu. CPU, float64.
Energies use hartree. Radii use bohr. SE is one estimated standard error.

## Physics checks

4 chains, 8192 production steps per chain, 1024 warm-up steps, width 1.0, block length 256.
Root seed 42. Chain seeds in ID order are (355231105, 3394225019, 2520480020, 1846748587).

| alpha | Method | Energy | SE | Exact trial energy | Mean r | SE | Exact mean r | Acceptance |
|---|---|---|---|---|---|---|---|---|
| 0.7 | PyTorch batch | -0.4541870 | 0.0036735 | -0.4550000 | 2.118464 | 0.031520 | 2.142857 | 0.529 |
| 0.7 | NumPy serial | -0.4586161 | 0.0052708 | -0.4550000 | 2.149421 | 0.031334 | 2.142857 | 0.534 |
| 1.0 | PyTorch batch | -0.5000000 | 0.0000000 | -0.5000000 | 1.549279 | 0.021034 | 1.500000 | 0.408 |
| 1.0 | NumPy serial | -0.5000000 | 0.0000000 | -0.5000000 | 1.503012 | 0.020652 | 1.500000 | 0.403 |
| 1.3 | PyTorch batch | -0.4751633 | 0.0081613 | -0.4550000 | 1.208505 | 0.015606 | 1.153846 | 0.312 |
| 1.3 | NumPy serial | -0.4530898 | 0.0087039 | -0.4550000 | 1.149256 | 0.017177 | 1.153846 | 0.308 |

Both observables pass a broad six-SE regression check. At alpha = 1 the
energy is constant. Only the radius in this table tests sampling there.
The backends use different random number generators.

A six-SE pass can hide a large deviation. Compare the PyTorch radius at
alpha = 1.3 with the exact value. A fresh PyTorch run at the same alpha
uses root seed 43, 4096 warm-up steps and 32768 production steps per chain.
It gives mean radius 1.163958 +/- 0.008528.
Both length and seed changed. This check cannot isolate either effect.

## Repeated-stream experiment

NumPy, alpha = 0.7, 32768 production steps per chain, 4096 warm-up steps, width 1.0, block length 256.

| Input | Mean energy | Reported SE |
|---|---|---|
| One chain, seed 42 | -0.4532472 | 0.0041122 |
| Four copies of that chain | -0.4532472 | 0.0020501 (invalid) |
| Four distinct streams | -0.4522288 | 0.0019548 |

Copying the trajectory mimics restarting the same sampler with identical
inputs. The copies add no information. The apparent reduction in SE is false.
The normal aggregation path rejects repeated chain IDs or unexpected seeds.
It cannot identify a worker that silently uses a different seed from the
one it reports. This is why we also check individual chains against Chapter 2.

## Dependence on block length and root seed

NumPy, alpha = 0.7, 4 chains of 8192 production steps, warm-up 1024, width 1.0.
Each row uses the same trajectories for all block lengths.

| Root seed | Energy | SE at 1 | SE at 32 | SE at 128 | SE at 256 | SE at 512 |
|---|---|---|---|---|---|---|
| 42 | -0.4586161 | 0.0012735 | 0.0043675 | 0.0049931 | 0.0052708 | 0.0054868 |
| 43 | -0.4458686 | 0.0009598 | 0.0030573 | 0.0037035 | 0.0036694 | 0.0035750 |
| 44 | -0.4583729 | 0.0022146 | 0.0082945 | 0.0101450 | 0.0100242 | 0.0102639 |
| 45 | -0.4445938 | 0.0009451 | 0.0029800 | 0.0035777 | 0.0039648 | 0.0037760 |

Length one ignores correlation. Inspect the spread across longer blocks
and independent runs. Extend the chains if the error scale keeps changing.
These four seeds cannot establish confidence interval coverage.

## Fixed-work CPU study

NumPy, alpha = 0.7, root seed 42, 4 chains, 32768 production steps each, warm-up 4096, width 1.0, block length 256. Estimated energy ESS = 10085.1.

| Workers | Pool startup (s) | Run (s) | Speedup | Efficiency | Energy ESS/s |
|---|---|---|---|---|---|
| 1 | 0 | 0.4466 | 1.00 | 100% | 22582 |
| 2 | 0.4745 | 0.4202 | 1.06 | 53.1% | 23999 |
| 4 | 0.5497 | 0.2204 | 2.03 | 50.7% | 45764 |

Every chain summary matched the serial result. The single worker runs
in the parent. Pool startup ends when every worker reaches a barrier.
Run time is the median of three repeats of the same work. It includes
warm-up, sampling, summary transfer and aggregation. It excludes pool
startup and teardown. Repeats do not increase the effective sample count.
For a single job, compare startup plus run time with the serial time.

One separate serial task peaked at 2.25 MiB of traced
allocations. This excludes untraced native memory and other processes.
The worker sends block means and scalar diagnostics. It keeps the full
trajectory locally. These timings depend on the host and current load.
This test covers one machine. Use the MPI check separately.
