"""Make the cube plots of 2-level factorial designs.

Run from the repository root:

    python docs/figures/factorial_cubes.py

The pictures are saved in docs/figures/output/, which git ignores.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

from doenut import design, plot  # noqa: E402

OUT = Path(__file__).resolve().parent / "output"

FACTORS = {
    "Temperature (°C)": [20, 80],
    "Time (min)": [10, 30],
    "pH": [4, 8],
}


def full_factorial_cube():
    runs = design.full_factorial(FACTORS, centre_points=3, randomise=False)
    fig = plt.figure(figsize=(5.5, 5))
    ax = fig.add_subplot(projection="3d")
    plot.plot_design_cube(
        runs, FACTORS, ax=ax, title="2³ full factorial + 3 centre points"
    )
    fig.tight_layout()
    fig.savefig(OUT / "full_factorial_cube.png", dpi=200)
    plt.close(fig)


def half_fraction_cubes():
    fig = plt.figure(figsize=(10, 5))
    for i, (gen, title) in enumerate(
        [
            ("C=AB", "Half fraction, C = AB (I = ABC)"),
            ("C=-AB", "Other half, C = −AB (I = −ABC)"),
        ]
    ):
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        runs = design.fractional_factorial(
            FACTORS, generators=[gen], randomise=False
        )
        plot.plot_design_cube(runs, FACTORS, ax=ax, title=title,
                              colour="tab:green" if i else "tab:blue")
    fig.tight_layout()
    fig.savefig(OUT / "half_fraction_cubes.png", dpi=200)
    plt.close(fig)


def replicated_cube():
    runs = design.fractional_factorial(
        FACTORS, resolution=3, replicates=2, centre_points=2, randomise=False
    )
    fig = plt.figure(figsize=(5.5, 5))
    ax = fig.add_subplot(projection="3d")
    plot.plot_design_cube(
        runs, FACTORS, ax=ax,
        title="2³⁻¹ half fraction, 2 replicates + 2 centre points",
    )
    fig.tight_layout()
    fig.savefig(OUT / "replicated_half_fraction_cube.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    full_factorial_cube()
    half_fraction_cubes()
    replicated_cube()
    print(f"Saved figures to {OUT}")
