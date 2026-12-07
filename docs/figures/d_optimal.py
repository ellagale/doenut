"""Make example pictures of D-optimal designs.

Run from the repository root:

    python docs/figures/d_optimal.py

The pictures are saved in docs/figures/output/, which git ignores.
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

from doenut import design  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solvent_descriptors import LABEL_OFFSETS, SOLVENTS  # noqa: E402

OUT = Path(__file__).resolve().parent / "output"
FACTORS = {"Temperature (°C)": [40, 100], "Time (min)": [10, 60]}


def constrained_region():
    """Hot and long runs decompose the product: T + t (coded) <= 1."""
    t_name, time_name = FACTORS
    grid = design.general_full_factorial(
        {t_name: np.linspace(40, 100, 7), time_name: np.linspace(10, 60, 6)}
    )
    coded = design.real_to_coded(grid, FACTORS)
    allowed = grid[(coded[t_name] + coded[time_name]) <= 0.6 + 1e-9]
    runs = design.d_optimal(allowed, 10, "quadratic", seed=1, randomise=False,
                            ranges={k: tuple(v) for k, v in FACTORS.items()})
    ranges = {k: tuple(v) for k, v in FACTORS.items()}
    rng = np.random.default_rng(0)
    random_effs = [
        design.d_efficiency(allowed.iloc[rng.choice(len(allowed), 10, replace=False)],
                            "quadratic", ranges)
        for _ in range(200)
    ]

    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.scatter(grid[t_name], grid[time_name], s=25, facecolor="white",
               edgecolor="0.7", label="not allowed")
    ax.scatter(allowed[t_name], allowed[time_name], s=25, color="0.6",
               label=f"candidates ({len(allowed)})")
    ax.scatter(runs[t_name], runs[time_name], s=120, facecolor="none",
               edgecolor="tab:green", linewidth=2.5, label="D-optimal 10 runs")
    # boundary line
    xs = np.linspace(40, 100, 50)
    cx = (xs - 70) / 30
    ys = 35 + 25 * (0.6 - cx)
    ax.plot(xs, ys, color="tab:red", linestyle="--", label="decomposition limit")
    ax.set_xlim(35, 105)
    ax.set_ylim(5, 65)
    ax.set_xlabel(t_name)
    ax.set_ylabel(time_name)
    ax.set_title("A quadratic design for an irregular region")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "d_optimal_region.png", dpi=150)
    plt.close(fig)
    return allowed, runs, random_effs


def solvent_pick():
    X = SOLVENTS.to_numpy(dtype=float)
    Z = (X - X.mean(0)) / X.std(0, ddof=1)
    U, S, _ = np.linalg.svd(Z, full_matrices=False)
    scores = pd.DataFrame(U[:, :2] * S[:2], index=SOLVENTS.index, columns=["t1", "t2"])
    picks = {
        "linear": design.d_optimal(scores, 5, "linear", seed=0, randomise=False),
        "quadratic": design.d_optimal(scores, 7, "quadratic", seed=0, randomise=False),
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    for ax, (model, runs) in zip(axes, picks.items()):
        ax.axhline(0, color="0.85", lw=0.8)
        ax.axvline(0, color="0.85", lw=0.8)
        chosen = set(runs["candidate"])
        for name, (t1, t2) in scores.iterrows():
            on = name in chosen
            ax.scatter(t1, t2, s=90 if on else 40,
                       color="tab:green" if on else "tab:grey", zorder=3)
            dx, dy, ha = LABEL_OFFSETS.get(name, (6, 4, "left"))
            ax.annotate(name, (t1, t2), textcoords="offset points", ha=ha,
                        xytext=(dx, dy), fontsize=9, weight="bold" if on else "normal")
        ax.set_title(f"D-optimal for a {model} model in t1, t2: {len(runs)} solvents")
        ax.set_xlabel("t1")
    axes[0].set_ylabel("t2")
    fig.tight_layout()
    fig.savefig(OUT / "d_optimal_solvents.png", dpi=150)
    plt.close(fig)
    return scores, picks


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    allowed, runs, random_effs = constrained_region()
    print(runs.to_string(), runs.attrs)
    print("random 10-run designs: median D-eff", np.median(random_effs).round(1),
          "max", np.max(random_effs).round(1))
    scores, picks = solvent_pick()
    for model, r in picks.items():
        print(model, list(r["candidate"]), round(r.attrs["d_efficiency"], 1))
