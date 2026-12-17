"""Plan and run each study before comparing with the reference report."""


def main() -> None:
    # 1. Scan alpha and compare energy and x^2 with exact results.
    # 2. Reuse one chain to compare blocks of 1, 8, 32, 128, and 512.
    # 3. Compare N = 2048, 8192, 32768 across 16 independent seeds.
    # 4. Compare proposal widths 0.1, 1, and 5 at fixed N.
    # 5. Compare initial positions -8, 0, and 8 after warm-up.
    raise NotImplementedError("Record errors, uncertainty, and mixing limitations")


if __name__ == "__main__":
    main()
