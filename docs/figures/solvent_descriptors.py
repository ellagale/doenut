"""Make example pictures for turning solvents into numeric factors.

Run from the repository root:

    python docs/figures/solvent_descriptors.py

The pictures are saved in docs/figures/output/, which git ignores.
The yields are simulated; the solvent properties are typical
handbook values at about 25 °C.
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402

OUT = Path(__file__).resolve().parent / "output"

# relative permittivity, dipole moment (D), molar volume (cm3/mol),
# Reichardt ET(30) (kcal/mol)
SOLVENTS = pd.DataFrame(
    [
        ("hexane", 1.9, 0.00, 131.6, 31.0),
        ("toluene", 2.4, 0.36, 106.3, 33.9),
        ("ethyl acetate", 6.0, 1.78, 97.7, 38.1),
        ("THF", 7.6, 1.75, 81.1, 37.4),
        ("DCM", 8.9, 1.60, 64.0, 40.7),
        ("acetone", 20.7, 2.88, 73.9, 42.2),
        ("ethanol", 24.5, 1.69, 58.4, 51.9),
        ("methanol", 32.7, 1.70, 40.5, 55.4),
        ("acetonitrile", 37.5, 3.92, 52.2, 45.6),
        ("DMSO", 46.7, 3.96, 71.0, 45.1),
        ("water", 78.4, 1.85, 18.1, 63.1),
    ],
    columns=["Solvent", "Permittivity", "Dipole (D)", "Molar volume", "ET(30)"],
).set_index("Solvent")

TESTED = ["hexane", "THF", "ethanol", "methanol", "acetonitrile", "DMSO"]
UNTESTED = ["toluene", "ethyl acetate", "acetone"]
EPS_RANGE = (1.9, 46.7)  # tested range of permittivity


def code(eps):
    lo, hi = EPS_RANGE
    return (np.asarray(eps) - (lo + hi) / 2) / ((hi - lo) / 2)


def true_yield(eps, T):
    """The 'real' chemistry: yield peaks at moderate polarity."""
    x = code(eps)
    return 62 + 6 * T + 8 * x - 9 * x**2 + 2 * T * x


def make_runs(seed=3):
    rng = np.random.default_rng(seed)
    rows = []
    for s in TESTED:
        for T in (-1, 1):
            y = true_yield(SOLVENTS.loc[s, "Permittivity"], T)
            if s == "methanol":
                y -= 9  # methanol also reacts with the substrate
            rows.append((s, SOLVENTS.loc[s, "Permittivity"], T, y + rng.normal(0, 1)))
    return pd.DataFrame(rows, columns=["Solvent", "Permittivity", "T", "Yield"])


def terms(eps, T):
    x = code(eps)
    T = np.asarray(T, dtype=float)
    return np.column_stack([T, x, x**2, T * x])


def descriptor_model():
    runs = make_runs()
    fits = {}
    for label, data in [("all six solvents", runs),
                        ("without methanol", runs[runs.Solvent != "methanol"])]:
        m = LinearRegression().fit(terms(data.Permittivity, data["T"]), data.Yield)
        fits[label] = (m, data)
    m, _ = fits["all six solvents"]
    resid = runs.Yield - m.predict(terms(runs.Permittivity, runs["T"]))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5),
                             gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    grid = np.linspace(*EPS_RANGE, 200)
    m2, _ = fits["without methanol"]
    for T, colour, name in [(-1, "tab:blue", "40 °C"), (1, "tab:red", "80 °C")]:
        ax.plot(grid, m2.predict(terms(grid, np.full_like(grid, T))), color=colour,
                label=f"model, {name}")
        sub = runs[runs["T"] == T]
        ax.scatter(sub.Permittivity, sub.Yield, color=colour, zorder=3)
        for s in UNTESTED:
            e = SOLVENTS.loc[s, "Permittivity"]
            ax.scatter(e, m2.predict(terms([e], [T]))[0], facecolor="white",
                       edgecolor=colour, s=60, zorder=3)
    for s in TESTED:
        e = SOLVENTS.loc[s, "Permittivity"]
        y = runs[runs.Solvent == s].Yield.max()
        ax.annotate(s, (e, y), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=9)
    for s in UNTESTED:
        e = SOLVENTS.loc[s, "Permittivity"]
        y = m2.predict(terms([e], [-1]))[0]
        ax.annotate(f"{s}\n(predicted)", (e, y), textcoords="offset points",
                    xytext=(0, -26), ha="center", fontsize=8, color="0.35")
    ax.set_xlabel("Relative permittivity of solvent")
    ax.set_ylabel("Yield (%)")
    ax.set_title("Solvent as a number: one curve, predictions for untested solvents")
    ax.legend(loc="lower right")

    ax = axes[1]
    order = runs.sort_values(["Permittivity", "T"]).index
    colours = ["tab:orange" if s == "methanol" else "tab:grey"
               for s in runs.loc[order, "Solvent"]]
    ax.bar(range(len(order)), resid[order], color=colours)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{s} {'+' if t > 0 else '−'}" for s, t in
                        zip(runs.loc[order, "Solvent"], runs.loc[order, "T"])],
                       rotation=70, fontsize=8)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Residual (%)")
    ax.set_title("Residuals with all six solvents:\nmethanol sits below the pattern")
    fig.tight_layout()
    fig.savefig(OUT / "solvent_descriptor_model.png", dpi=150)
    plt.close(fig)
    return runs, fits, resid


# where to put each solvent's name on the map, to avoid overlaps
LABEL_OFFSETS = {
    "ethyl acetate": (6, -12, "left"),
    "DMSO": (6, -12, "left"),
    "ethanol": (-6, 4, "right"),
    "THF": (-6, 4, "right"),
}


def principal_properties(n_pick=5):
    X = SOLVENTS.to_numpy(dtype=float)
    Z = (X - X.mean(0)) / X.std(0, ddof=1)
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    scores = U[:, :2] * S[:2]
    explained = S**2 / (S**2).sum()
    # spread the picks over the map: start at the ends of t1 and t2, then
    # keep adding the solvent farthest from those already picked (maximin)
    picked = [int(np.argmin(scores[:, 0])), int(np.argmax(scores[:, 0])),
              int(np.argmin(scores[:, 1]))]
    while len(picked) < n_pick:
        dist = np.linalg.norm(scores[:, None, :] - scores[picked][None], axis=2)
        nearest = dist.min(axis=1)
        nearest[picked] = -1
        picked.append(int(np.argmax(nearest)))

    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.axhline(0, color="0.85", lw=0.8)
    ax.axvline(0, color="0.85", lw=0.8)
    for i, s in enumerate(SOLVENTS.index):
        chosen = i in picked
        ax.scatter(*scores[i], s=80 if chosen else 40,
                   color="tab:green" if chosen else "tab:grey", zorder=3)
        dx, dy, ha = LABEL_OFFSETS.get(s, (6, 4, "left"))
        ax.annotate(s, scores[i], textcoords="offset points",
                    xytext=(dx, dy), ha=ha,
                    fontsize=9, weight="bold" if chosen else "normal")
    scale = 1.4
    for j, name in enumerate(SOLVENTS.columns):
        ax.annotate("", xy=Vt[:2, j] * scale, xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", color="tab:purple"))
        ax.text(*(Vt[:2, j] * scale * 1.15), name, color="tab:purple", fontsize=8,
                ha="center", va="center",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))
    ax.set_ylim(-1.9, 1.6)
    ax.set_xlabel(f"t1 (first principal property, {explained[0]:.0%} of variation)")
    ax.set_ylabel(f"t2 (second principal property, {explained[1]:.0%})")
    ax.set_title("Solvent map from four properties; green = 5 solvents chosen to span it")
    fig.tight_layout()
    fig.savefig(OUT / "solvent_map.png", dpi=150)
    plt.close(fig)
    return scores, explained, Vt, [SOLVENTS.index[i] for i in picked]


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    runs, fits, resid = descriptor_model()
    print(runs.round(1).to_string())
    for label, (m, d) in fits.items():
        pred = m.predict(terms(d.Permittivity, d["T"]))
        s = np.sqrt(((d.Yield - pred) ** 2).sum() / (len(d) - 5))
        print(label, np.round(m.intercept_, 1), np.round(m.coef_, 2), "s =", round(s, 2))
    print("residuals", resid.round(1).tolist())
    m2 = fits["without methanol"][0]
    for s in UNTESTED + ["water"]:
        e = SOLVENTS.loc[s, "Permittivity"]
        print(s, [round(float(m2.predict(terms([e], [T]))[0]), 1) for T in (-1, 1)],
              "true", [round(float(true_yield(e, T)), 1) for T in (-1, 1)])
    scores, explained, Vt, picked = principal_properties()
    print("explained", explained.round(2), "loadings", Vt[:2].round(2), "picked", picked)
    print(pd.DataFrame(scores, index=SOLVENTS.index, columns=["t1", "t2"]).round(2))
