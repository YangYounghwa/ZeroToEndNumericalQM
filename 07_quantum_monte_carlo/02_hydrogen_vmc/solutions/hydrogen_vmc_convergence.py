"""Write controlled hydrogen VMC studies to VALIDATION.md."""

from pathlib import Path

import hydrogen_vmc_numpy_solution as nv
import hydrogen_vmc_torch_solution as tv
import numpy as np
import torch
from hydrogen_statistics import block_estimate, exact_energy


def main() -> None:
    lines = [
        "# Hydrogen VMC validation",
        "",
        f"CPU; NumPy {np.__version__}; PyTorch {torch.__version__}.",
        "",
        "Fixed proton; atomic units; no radial cutoff or spatial grid.",
        "SE denotes an estimated standard error. Seeds are fixed.",
        "",
        "## Alpha scan and independent references",
        "",
        "N = 32768; warm-up = 4096; proposal width = 1; block length = 256.",
        "Seeds: NumPy 42, PyTorch 43, independent direct sampler 44.",
        "The direct sampler uses block length 1 because its draws are independent.",
        "",
        "| alpha | method | energy | SE | exact | mean r | exact r | acceptance |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for alpha in (0.7, 1.0, 1.3):
        xn, rn = nv.sample(alpha, seed=42)
        xt, rt = tv.sample(alpha, seed=43)
        xd = nv.direct_sample(alpha, 32768, seed=44)
        estimates = []
        for name, x, rate, block in (
            ("NumPy", xn, rn, 256),
            ("PyTorch", xt.cpu().numpy(), rt, 256),
            ("direct", xd, 1.0, 1),
        ):
            result = block_estimate(nv.local_energy(x, alpha), block)
            estimates.append(result)
            lines.append(
                f"| {alpha} | {name} | {result.mean:.7f} | {result.stderr:.7f} | "
                f"{exact_energy(alpha):.7f} | {nv.radii(x).mean():.6f} | "
                f"{3 / (2 * alpha):.6f} | {rate:.3f} |"
            )
            assert abs(result.mean - exact_energy(alpha)) <= 6 * result.stderr + 1e-14
        for result in estimates[1:]:
            combined = np.hypot(result.stderr, estimates[0].stderr)
            assert abs(result.mean - estimates[0].mean) <= 6 * combined + 1e-14
    lines.extend(
        [
            "",
            "All energies agree with the exact expectation within six estimated",
            "standard errors. The independent methods agree within six combined SE.",
            "At alpha = 1 this energy check is trivial. The position tests are essential.",
            "Direct sampling is a special benchmark, not a general electronic algorithm.",
            "",
            "## Radial and angular observables",
            "",
            "NumPy; alpha = 0.7; N = 32768; seed = 71; block length = 256.",
            "",
            "| observable | estimate | SE | exact |",
            "|---|---|---|---|",
        ]
    )
    x, _ = nv.sample(0.7, seed=71)
    r = nv.radii(x)
    for name, values, expected in (
        ("r", r, 3 / 1.4),
        ("r^2", r**2, 3 / 0.7**2),
        ("1/r", 1 / r, 0.7),
        ("x/r", x[:, 0] / r, 0),
        ("(z/r)^2", (x[:, 2] / r) ** 2, 1 / 3),
    ):
        result = block_estimate(values, 256)
        lines.append(
            f"| {name} | {result.mean:.7f} | {result.stderr:.7f} | {expected:.7f} |"
        )
    lines.extend(
        [
            "",
            "## Block length",
            "",
            "Same NumPy chain as the moment table; local-energy observable.",
            "",
            "| block length | blocks | SE | naive SE | effective samples |",
            "|---|---|---|---|---|",
        ]
    )
    energy = nv.local_energy(x, 0.7)
    for size in (1, 8, 32, 128, 256, 512, 1024):
        result = block_estimate(energy, size)
        lines.append(
            f"| {size} | {result.blocks} | {result.stderr:.7f} | "
            f"{result.naive_stderr:.7f} | {result.effective_samples:.1f} |"
        )
    lines.extend(
        [
            "",
            "Long blocks reduce residual correlation but leave fewer block means.",
            "Inspect the error scale; a minimum block count alone is insufficient.",
            "",
            "## Sample count",
            "",
            "NumPy; alpha = 0.7; width = 1; warm-up = 4096; block length = 128.",
            "Each row uses seeds 100 through 115.",
            "",
            "| N | mean energy | RMSE vs exact | RMS reported SE | within 2 SE |",
            "|---|---|---|---|---|",
        ]
    )
    for count in (2048, 8192, 32768):
        means = []
        errors = []
        for seed in range(100, 116):
            x, _ = nv.sample(0.7, num_samples=count, seed=seed)
            result = block_estimate(nv.local_energy(x, 0.7), 128)
            means.append(result.mean)
            errors.append(result.stderr)
        residual = np.asarray(means) - exact_energy(0.7)
        ses = np.asarray(errors)
        rmse = float(np.sqrt(np.mean(residual**2)))
        rms_se = float(np.sqrt(np.mean(ses**2)))
        covered = int(np.count_nonzero(abs(residual) <= 2 * ses))
        lines.append(
            f"| {count} | {np.mean(means):.7f} | {rmse:.7f} | "
            f"{rms_se:.7f} | {covered}/16 |"
        )
    lines.extend(
        [
            "",
            "Sixteen runs give a coarse check, not a precise coverage measurement.",
            "Close nuclear approaches produce non-Gaussian energy tails.",
            "",
            "## Proposal width",
            "",
            "NumPy; alpha = 0.7; N = 32768; warm-up = 4096; seed = 37.",
            "",
            "| width | acceptance | mean r | energy | SE (128) | SE (512) |",
            "|---|---|---|---|---|---|",
        ]
    )
    for width in (0.1, 1.0, 5.0):
        x, rate = nv.sample(0.7, proposal_width=width, seed=37)
        a = block_estimate(nv.local_energy(x, 0.7), 128)
        b = block_estimate(nv.local_energy(x, 0.7), 512)
        lines.append(
            f"| {width} | {rate:.3f} | {nv.radii(x).mean():.6f} | "
            f"{a.mean:.7f} | {a.stderr:.7f} | {b.stderr:.7f} |"
        )
    lines.extend(
        [
            "",
            "High acceptance alone does not establish adequate exploration.",
            "The small-width case may require longer runs and longer blocks.",
            "",
            "## Starting position and warm-up",
            "",
            "NumPy; alpha = 0.7; N = 32768; width = 1; block length = 256.",
            "Starts lie on the x axis. Compare warm-up lengths using the same seed.",
            "",
            "| start x | warm-up | seed | mean r | energy | SE |",
            "|---|---|---|---|---|---|",
        ]
    )
    for start, seed in ((0.01, 61), (1.0, 62), (12.0, 63)):
        for warmup in (0, 4096):
            x, _ = nv.sample(
                0.7, warmup=warmup, initial_position=(start, 0.0, 0.0), seed=seed
            )
            result = block_estimate(nv.local_energy(x, 0.7), 256)
            lines.append(
                f"| {start} | {warmup} | {seed} | {nv.radii(x).mean():.6f} | "
                f"{result.mean:.7f} | {result.stderr:.7f} |"
            )
    lines.extend(
        [
            "",
            "The pre-drawn random arrays change with run length; these are not",
            "paired continuations of one trajectory. This is a sensitivity check.",
            "The error bars do not account for initialization bias.",
            "",
            "## Nuclear limit",
            "",
            "| r | local energy (alpha=0.7) | local energy (alpha=1) |",
            "|---|---|---|",
        ]
    )
    for radius in (1.0, 0.1, 0.001, 0.000001):
        x = np.array([[radius, 0.0, 0.0]], dtype=np.float64)
        lines.append(
            f"| {radius:g} | {nv.local_energy(x, 0.7)[0]:.6f} | "
            f"{nv.local_energy(x, 1.0)[0]:.6f} |"
        )
    lines.extend(
        [
            "",
            "No radius clipping is used. Non-cusp local energy diverges, but its",
            "expectation and variance are finite under the radial probability measure.",
            "Its fourth moment diverges. Do not interpret a smooth variance estimate",
            "from a short chain as a reliable convergence certificate.",
            "",
            "## Limits",
            "",
            "This is a one-electron calculation with a fixed proton. It omits recoil,",
            "relativistic terms, electron repulsion, and periodic solid-state physics.",
            "The alpha scan includes the exact state; it is not a stochastic optimizer.",
            "Block independence needs inspection. CUDA needs a separate available device.",
            "",
        ]
    )
    output = Path(__file__).resolve().parents[1] / "VALIDATION.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
