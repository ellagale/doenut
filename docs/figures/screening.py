"""Make example pictures of screening designs and their aliasing.

Run from the repository root:

    python docs/figures/screening.py

The pictures are saved in docs/figures/output/, which git ignores.
"""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from doenut import design, plot  # noqa: E402

OUT = Path(__file__).resolve().parent / "output"

SIX = {f"x{i}": [-1, 1] for i in range(6)}
THREE = {"Temperature (°C)": [20, 80], "Time (min)": [10, 30], "pH": [4, 8]}


def alias_comparison():
    """The same six factors screened three ways."""
    designs = [
        ("Fractional factorial, 8 runs (res III)",
         design.fractional_factorial(SIX, resolution=3, randomise=False, coded=True)),
        ("Plackett-Burman, 12 runs",
         design.plackett_burman(SIX, runs=12, randomise=False, coded=True)),
        ("Definitive screening, 13 runs: no main effect is aliased",
         design.definitive_screening(SIX, randomise=False, coded=True)),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(10, 11))
    for ax, (title, runs) in zip(axes, designs):
        plot.plot_alias_matrix(
            design.alias_matrix(runs, quadratic=True), ax=ax, title=title
        )
    fig.tight_layout()
    fig.savefig(OUT / "screening_alias_comparison.png", dpi=200)
    plt.close(fig)


def plackett_burman_grid():
    """The 12-run Plackett-Burman design as a grid of high and low."""
    runs = design.plackett_burman(
        {chr(65 + i) if i < 8 else "JKL"[i - 8]: [-1, 1] for i in range(11)},
        randomise=False, coded=True,
    )
    fig, ax = plt.subplots(figsize=(6.5, 6))
    cmap = ListedColormap(["#d9d9d9", "#2b6cb0"])
    ax.imshow(runs.to_numpy(), cmap=cmap, vmin=-1, vmax=1)
    for (i, j), v in np.ndenumerate(runs.to_numpy()):
        ax.text(j, i, "+" if v > 0 else "−", ha="center", va="center",
                color="white" if v > 0 else "black", fontsize=11)
    ax.set_xticks(range(11))
    ax.set_xticklabels(runs.columns)
    ax.set_yticks(range(12))
    ax.set_yticklabels(runs.index)
    ax.set_xlabel("Factor")
    ax.set_ylabel("Run (standard order)")
    ax.set_title("12-run Plackett-Burman design for 11 factors")
    fig.tight_layout()
    fig.savefig(OUT / "plackett_burman_12.png", dpi=200)
    plt.close(fig)


def dsd_cube():
    runs = design.definitive_screening(THREE, randomise=False)
    fig = plt.figure(figsize=(5.5, 5.2))
    ax = fig.add_subplot(projection="3d")
    plot.plot_design_cube(
        runs, THREE, ax=ax, colour="tab:red",
        title="Definitive screening design, 3 factors",
    )
    fig.tight_layout()
    fig.savefig(OUT / "dsd_cube.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    alias_comparison()
    plackett_burman_grid()
    dsd_cube()
    print(f"Saved figures to {OUT}")
