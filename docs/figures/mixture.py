"""Make example pictures of mixture designs.

Run from the repository root:

    python docs/figures/mixture.py

The pictures are saved in docs/figures/output/, which git ignores.
The responses are simulated.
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

SOLVENTS = ["Water", "Ethanol", "Acetone"]
BOUNDS = {"Water": [0.1, 0.6], "Ethanol": [0.1, 0.5], "Acetone": [0.2, 0.7]}


def standard_designs():
    designs = [
        ("Simplex lattice {3, 2}: 6 blends",
         design.simplex_lattice(SOLVENTS, 2, randomise=False)),
        ("Simplex lattice {3, 3}: 10 blends",
         design.simplex_lattice(SOLVENTS, 3, randomise=False)),
        ("Simplex centroid with axial blends",
         design.simplex_centroid(SOLVENTS, axial=True, randomise=False)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (title, runs) in zip(axes, designs):
        plot.plot_mixture_design(runs, SOLVENTS, ax=ax, title=title)
    fig.tight_layout()
    fig.savefig(OUT / "mixture_designs.png", dpi=150)
    plt.close(fig)


def constrained_design():
    ev = design.extreme_vertices(BOUNDS, randomise=False)
    chosen = design.d_optimal(ev, 7, "scheffe_quadratic", seed=0, randomise=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    plot.plot_mixture_design(ev, SOLVENTS, ax=axes[0], region=BOUNDS,
                             title=f"Extreme vertices: {len(ev)} blends")
    plot.plot_mixture_design(chosen, SOLVENTS, ax=axes[1], region=BOUNDS,
                             colour="tab:green", label_runs=False,
                             title=f"D-optimal pick for a quadratic model: {len(chosen)} blends")
    fig.tight_layout()
    fig.savefig(OUT / "mixture_constrained.png", dpi=150)
    plt.close(fig)
    return ev, chosen


def true_yield(blend):
    w, e, a = blend[:, 0], blend[:, 1], blend[:, 2]
    return 40 * w + 60 * e + 50 * a + 70 * w * e - 30 * e * a + 120 * w * e * a


def fitted_surface(seed=4):
    rng = np.random.default_rng(seed)
    runs = design.simplex_centroid(SOLVENTS, axial=True, randomise=False)
    y = true_yield(runs.to_numpy()) + rng.normal(0, 1.0, len(runs))
    results = {}
    for order in ("quadratic", "special_cubic"):
        terms = doenut.scheffe_terms(runs, order=order)
        model = LinearRegression(fit_intercept=False).fit(terms, y)
        results[order] = (terms.columns.tolist(), model.coef_)

    # grid over the triangle
    n = 80
    pts = np.array([(i / n, j / n, 1 - i / n - j / n)
                    for i in range(n + 1) for j in range(n + 1 - i)])
    grid = pd.DataFrame(pts, columns=SOLVENTS)
    terms = doenut.scheffe_terms(grid, order="special_cubic")
    names, coef = results["special_cubic"]
    pred = terms[names].to_numpy() @ coef
    xs, ys = plot.ternary_xy(pts)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    plot._draw_triangle(ax, SOLVENTS, gridlines=False)
    cs = ax.tricontourf(xs, ys, pred, levels=12, cmap="viridis")
    ax.tricontour(xs, ys, pred, levels=12, colors="white", linewidths=0.5)
    fig.colorbar(cs, ax=ax, shrink=0.8, label="Predicted yield (%)")
    rx, ry = plot.ternary_xy(runs.to_numpy())
    ax.scatter(rx, ry, color="white", edgecolor="black", s=40, zorder=3)
    best = pts[np.argmax(pred)]
    bx, by = plot.ternary_xy(best[None, :])
    ax.scatter(bx, by, marker="*", s=250, color="tab:red", edgecolor="black", zorder=4)
    ax.set_title("Special cubic Scheffé model fitted to a simplex centroid design")
    fig.tight_layout()
    fig.savefig(OUT / "mixture_surface.png", dpi=150)
    plt.close(fig)
    return runs, y, results, best, pred.max()


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    standard_designs()
    ev, chosen = constrained_design()
    print(ev.round(3).to_string())
    print(chosen.round(3).to_string(), chosen.attrs)
    runs, y, results, best, top = fitted_surface()
    print(pd.concat([runs.round(3), pd.Series(y.round(1), index=runs.index, name="y")], axis=1))
    for order, (names, coef) in results.items():
        print(order, dict(zip(names, coef.round(1))))
    print("best blend", best.round(3), round(top, 1))
