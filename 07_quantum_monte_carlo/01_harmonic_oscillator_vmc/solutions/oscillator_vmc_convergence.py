"""Generate reproducible sampling and uncertainty studies as Markdown."""

from pathlib import Path

import numpy as np
import oscillator_vmc_numpy_solution as nv
import oscillator_vmc_torch_solution as tv
import torch
from vmc_statistics import block_estimate, exact_energy


def main() -> None:
    lines = [
        "# Oscillator VMC validation",
        "",
        f"CPU; NumPy {np.__version__}; PyTorch {torch.__version__}.",
        "",
        "All uncertainties are estimated one-standard-error values.",
        "Seeds are fixed. Statistical agreement is not a proof of convergence.",
        "No finite grid or box is used.",
        "",
        "## Alpha scan and backend comparison",
        "",
        "N = 32768; warm-up = 2048; proposal width = 1; block size = 256.",
        "NumPy seed = 42; PyTorch seed = 43. Streams are independent.",
        "",
        "| alpha | backend | energy | SE | exact | x^2 | exact x^2 | acceptance |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for alpha in (0.5, 0.8, 1.0, 1.5, 2.0):
        x_n, rate_n = nv.sample(alpha, num_samples=32768, seed=42)
        x_t, rate_t = tv.sample(alpha, num_samples=32768, seed=43)
        results = []
        for backend, x, rate in (
            ("NumPy", x_n, rate_n),
            ("PyTorch", x_t.cpu().numpy(), rate_t),
        ):
            estimate = block_estimate(nv.local_energy(x, alpha), 256)
            results.append(estimate)
            lines.append(
                f"| {alpha} | {backend} | {estimate.mean:.7f} | "
                f"{estimate.stderr:.7f} | {exact_energy(alpha):.7f} | "
                f"{np.mean(x**2):.6f} | {1 / (2 * alpha):.6f} | {rate:.3f} |"
            )
            assert (
                abs(estimate.mean - exact_energy(alpha)) <= 5 * estimate.stderr + 1e-14
            )
        difference = abs(results[0].mean - results[1].mean)
        combined = np.hypot(results[0].stderr, results[1].stderr)
        assert difference <= 5 * combined + 1e-14
    lines.extend(
        [
            "",
            "Both backends agree with the exact energies and each other",
            "within five estimated standard errors. Alpha = 1 is a deterministic",
            "energy check only. Position-moment tests check the sampler separately.",
            "",
            "## Block size",
            "",
            "One NumPy chain: alpha = 0.5, N = 32768, seed = 91.",
            "",
            "| block length | blocks | energy SE | naive SE | effective samples |",
            "|---|---|---|---|---|",
        ]
    )
    x, _ = nv.sample(0.5, num_samples=32768, seed=91)
    energies = nv.local_energy(x, 0.5)
    for size in (1, 8, 32, 128, 256, 512, 1024):
        result = block_estimate(energies, size)
        lines.append(
            f"| {size} | {result.blocks} | {result.stderr:.7f} | "
            f"{result.naive_stderr:.7f} | {result.effective_samples:.1f} |"
        )
    lines.extend(
        [
            "",
            "Block length 1 treats correlated values as independent.",
            "Inspect the larger blocks for a stable error scale. Very large blocks",
            "leave few block means, so the estimated error itself becomes noisy.",
            "",
            "## Sample count across independent seeds",
            "",
            "NumPy; alpha = 0.5; proposal width = 1; warm-up = 2048; block length = 128.",
            "Each row uses seeds 100 through 115. RMSE includes observed bias.",
            "",
            "| N | mean energy | RMSE vs exact | RMS reported SE | coverage within 2 SE |",
            "|---|---|---|---|---|",
        ]
    )
    for count in (2048, 8192, 32768):
        estimates = []
        errors = []
        for seed in range(100, 116):
            x, _ = nv.sample(0.5, num_samples=count, seed=seed)
            result = block_estimate(nv.local_energy(x, 0.5), 128)
            estimates.append(result.mean)
            errors.append(result.stderr)
        means = np.asarray(estimates)
        ses = np.asarray(errors)
        rmse = float(np.sqrt(np.mean((means - exact_energy(0.5)) ** 2)))
        rms_se = float(np.sqrt(np.mean(ses**2)))
        coverage = int(np.count_nonzero(abs(means - exact_energy(0.5)) <= 2 * ses))
        lines.append(
            f"| {count} | {means.mean():.7f} | {rmse:.7f} | "
            f"{rms_se:.7f} | {coverage}/16 |"
        )
    lines.extend(
        [
            "",
            "Sixteen runs give only a coarse uncertainty calibration.",
            "An individual error need not decrease with sample count.",
            "",
            "## Proposal width",
            "",
            "NumPy; alpha = 0.5; N = 32768; warm-up = 2048; seed = 37.",
            "",
            "| width | acceptance | x^2 | energy | SE (128) | SE (512) |",
            "|---|---|---|---|---|---|",
        ]
    )
    for width in (0.1, 1.0, 5.0):
        x, rate = nv.sample(0.5, num_samples=32768, proposal_width=width, seed=37)
        a = block_estimate(nv.local_energy(x, 0.5), 128)
        b = block_estimate(nv.local_energy(x, 0.5), 512)
        lines.append(
            f"| {width} | {rate:.3f} | {np.mean(x**2):.6f} | "
            f"{a.mean:.7f} | {a.stderr:.7f} | {b.stderr:.7f} |"
        )
    lines.extend(
        [
            "",
            "High acceptance can coexist with poor mixing. The small-width",
            "case needs longer blocks and longer runs before trusting its error bar.",
            "",
            "## Initial position",
            "",
            "NumPy; alpha = 0.5; N = 32768; width = 1; warm-up = 2048.",
            "",
            "| start | seed | mean x | x^2 | energy | SE (256) |",
            "|---|---|---|---|---|---|",
        ]
    )
    for start, seed in ((-8.0, 61), (0.0, 62), (8.0, 63)):
        x, _ = nv.sample(0.5, num_samples=32768, initial_x=start, seed=seed)
        result = block_estimate(nv.local_energy(x, 0.5), 256)
        lines.append(
            f"| {start} | {seed} | {x.mean():.6f} | {np.mean(x**2):.6f} | "
            f"{result.mean:.7f} | {result.stderr:.7f} |"
        )
    lines.extend(
        [
            "",
            "These starts probe warm-up sensitivity for this simple density.",
            "They do not establish a general warm-up length for other problems.",
            "",
            "## Limits",
            "",
            "The alpha scan includes the known exact minimum. It is not an optimizer.",
            "The Gaussian density is unimodal. This example does not test barriers,",
            "fermion nodes, electron correlation, Coulomb cusps, or periodic solids.",
            "Block errors are estimates. No automatic plateau detector is used.",
            "A deterministic local-energy result cannot validate a probability sampler.",
            "CUDA is optional and must be tested separately when available.",
            "",
        ]
    )
    output = Path(__file__).resolve().parents[1] / "VALIDATION.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
