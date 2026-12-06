"""Make the pictures of response surface designs.

Run from the repository root:

    python docs/figures/response_surface.py

The pictures are saved in docs/figures/output/, which git ignores.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

from doenut import design, plot  # noqa: E402

OUT = Path(__file__).resolve().parent / "output"

TWO = {"Temperature (°C)": [20, 80], "Time (min)": [10, 30]}
THREE = {"Temperature (°C)": [20, 80], "Time (min)": [10, 30], "pH": [4, 8]}


def ccd_kinds_square():
    """The three kinds of central composite design, for two factors."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    for ax, kind, title in zip(
        axes,
        ("circumscribed", "inscribed", "faced"),
        ("Circumscribed (CCC), α = 1.41", "Inscribed (CCI)",
         "Face-centred (CCF), α = 1"),
    ):
        runs = design.central_composite(
            TWO, kind=kind, centre_points=3, randomise=False
        )
        plot.plot_design_square(runs, TWO, ax=ax, title=title)
    fig.tight_layout()
    fig.savefig(OUT / "ccd_kinds_2_factors.png", dpi=200)
    plt.close(fig)


def ccd_cube():
    runs = design.central_composite(THREE, centre_points=3, randomise=False)
    fig = plt.figure(figsize=(5.5, 5.2))
    ax = fig.add_subplot(projection="3d")
    ax.view_init(elev=15, azim=-28)
    ax.set_proj_type("ortho")
    plot.plot_design_cube(
        runs, THREE, ax=ax, show_unused_corners=False,
        title="Circumscribed CCD, 3 factors (α = 1.68)",
    )
    fig.tight_layout()
    fig.savefig(OUT / "ccd_cube.png", dpi=200)
    plt.close(fig)


def box_behnken_cube():
    runs = design.box_behnken(THREE, centre_points=3, randomise=False)
    fig = plt.figure(figsize=(5.5, 5.2))
    ax = fig.add_subplot(projection="3d")
    plot.plot_design_cube(
        runs, THREE, ax=ax, title="Box-Behnken, 3 factors",
        colour="tab:green",
    )
    fig.tight_layout()
    fig.savefig(OUT / "box_behnken_cube.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    ccd_kinds_square()
    ccd_cube()
    box_behnken_cube()
    print(f"Saved figures to {OUT}")
