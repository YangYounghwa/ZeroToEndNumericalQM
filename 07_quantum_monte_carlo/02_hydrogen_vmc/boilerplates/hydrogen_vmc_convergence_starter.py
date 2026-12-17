"""Plan studies before reading the reference validation report."""


def main() -> None:
    # Scan alpha = 0.7, 1, 1.3 and measure radial and energy errors.
    # Compare Cartesian Metropolis with direct Gamma-radius sampling.
    # Compare block sizes while retaining at least 16 blocks.
    # Compare sample counts across several seeds.
    # Compare proposal widths and near/far starting positions.
    # Inspect the local energy as r tends to zero without clipping r.
    raise NotImplementedError("Record numerical values, uncertainty, and limitations")


if __name__ == "__main__":
    main()
