"""Make example pictures of categorical factors and blocking.

Run from the repository root:

    python docs/figures/categorical.py

The pictures are saved in docs/figures/output/, which git ignores.
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402

import doenut  # noqa: E402
from doenut import design, plot  # noqa: E402

OUT = Path(__file__).resolve().parent / "output"

NUMERIC = {"Temperature (°C)": [20, 80], "Time (min)": [10, 30]}
FACTORS = {**NUMERIC, "Solvent": ["water", "ethanol"]}
COLOURS = {"water": "tab:blue", "ethanol": "tab:red"}


def two_solvent_design():
    """A 2x2 factorial run once in each solvent."""
    runs = design.full_factorial(FACTORS, centre_points=2, randomise=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, solvent in zip(axes, FACTORS["Solvent"]):
        sub = runs[runs["Solvent"] == solvent]
        plot.plot_design_square(
            sub, NUMERIC, ax=ax, colour=COLOURS[solvent],
            title=f"Solvent = {solvent} ({len(sub)} runs)",
        )
    fig.suptitle("One design, crossed with two solvents: 12 runs in all")
    fig.tight_layout()
    fig.savefig(OUT / "categorical_two_solvents.png", dpi=150)
    plt.close(fig)
    return runs


def simulated_yield(runs, seed=10):
    """Yield that rises with temperature, faster in water."""
    rng = np.random.default_rng(seed)
    coded = design.real_to_coded(runs[list(NUMERIC)], NUMERIC)
    T, t = coded.iloc[:, 0].to_numpy(), coded.iloc[:, 1].to_numpy()
    water = np.where(runs["Solvent"] == "water", 1, -1)
    return 60 + 8 * T + 3 * t + water * (4 + 3 * T) + rng.normal(0, 1.5, len(runs))


def combined_vs_separate(runs):
    """Lines of yield against temperature from three ways of modelling."""
    y = simulated_yield(runs)
    coded = runs.copy()
    coded[list(NUMERIC)] = design.real_to_coded(runs[list(NUMERIC)], NUMERIC)
    coded = coded.rename(columns={"Temperature (°C)": "T", "Time (min)": "t"})
    encoded, groups = doenut.encode_categoricals(
        coded[["T", "t", "Solvent"]].reset_index(drop=True)
    )
    full, _ = doenut.add_higher_order_terms(
        encoded, add_squares=False, categorical_groups=groups
    )
    full["T*t*Solvent[water]"] = full["T*t"] * full["Solvent[water]"]
    shift_only = encoded[["T", "t", "Solvent[water]"]]

    grid_T = np.linspace(-1, 1, 50)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    titles = [
        "Two separate models",
        "One model, all solvent interactions\n(the same lines)",
        "One model, solvent shift only\n(parallel lines: misses the T x solvent effect)",
    ]
    for ax, title in zip(axes, titles):
        for solvent in FACTORS["Solvent"]:
            mask = (runs["Solvent"] == solvent).to_numpy()
            ax.scatter(20 + 30 * (coded["T"][mask] + 1), y[mask],
                       color=COLOURS[solvent], alpha=0.7)
        ax.set_title(title)
        ax.set_xlabel("Temperature (°C)")
    axes[0].set_ylabel("Yield (%)")

    for solvent in FACTORS["Solvent"]:
        sign = 1 if solvent == "water" else -1
        grid = pd.DataFrame({"T": grid_T, "t": 0.0, "Solvent[water]": sign})
        mask = (runs["Solvent"] == solvent).to_numpy()
        sub = encoded.loc[mask, ["T", "t"]]
        sub = sub.assign(**{"T*t": sub["T"] * sub["t"]})
        sep = LinearRegression().fit(sub, y[mask])
        g = grid[["T", "t"]].assign(**{"T*t": 0.0})
        x = 20 + 30 * (grid_T + 1)
        axes[0].plot(x, sep.predict(g), color=COLOURS[solvent], label=solvent)

        comb = LinearRegression().fit(full, y)
        g_full = grid.assign(**{"T*t": 0.0})
        g_full["T*Solvent[water]"] = g_full["T"] * sign
        g_full["t*Solvent[water]"] = 0.0
        g_full["T*t*Solvent[water]"] = 0.0
        axes[1].plot(x, comb.predict(g_full[full.columns]), color=COLOURS[solvent])

        shift = LinearRegression().fit(shift_only, y)
        axes[2].plot(x, shift.predict(grid[shift_only.columns]),
                     color=COLOURS[solvent])
    axes[0].legend(title="Solvent")
    fig.tight_layout()
    fig.savefig(OUT / "categorical_combined_vs_separate.png", dpi=150)
    plt.close(fig)


def blocked_cube():
    """A 2^3 factorial split over two days, blocked on ABC."""
    three = {"Temperature (°C)": [20, 80], "Time (min)": [10, 30], "pH": [4, 8]}
    runs = design.full_factorial(three, blocks=2, randomise=False)
    fig = plt.figure(figsize=(11, 5))
    for i, (block, colour) in enumerate([(1, "tab:green"), (2, "tab:purple")]):
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        plot.plot_design_cube(
            runs[runs["Block"] == block], three, ax=ax, colour=colour,
            title=f"Day {block}: {(runs['Block'] == block).sum()} runs",
        )
    fig.suptitle("A 2³ factorial in two blocks (block = sign of ABC)")
    fig.tight_layout()
    fig.savefig(OUT / "blocked_cube.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    runs = two_solvent_design()
    combined_vs_separate(runs)
    blocked_cube()
    print(f"Saved pictures to {OUT}")
