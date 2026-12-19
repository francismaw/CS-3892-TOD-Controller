from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
runs = pd.read_csv(ROOT / "runs.csv")
base, full = "Original TOD", "Improved TOD"
variants = list("ABCDEF") + [full]
metrics = ["l_per_100km", "lph_per_car", "fuel_l", "flow"]
rows, differences = [], []
assert len(runs) == 1120
for density, group in runs.groupby("density"):
    for metric in metrics:
        y = group.pivot(index="seed", columns="experiment", values=metric)
        assert list(y.index) == list(range(10)) and set(y) == set(variants + [base])
        contrasts = {name: y[name] - y[base] for name in variants}
        # On minus off within each of the four settings of the other factors.
        for factor, on, off in [
            ("Prediction", ["A", "D", "E", full], [base, "B", "C", "F"]),
            ("Asymmetry", ["B", "D", "F", full], [base, "A", "C", "E"]),
            ("Damping", ["C", "E", "F", full], [base, "A", "B", "D"]),
        ]:
            changes = []
            for high, low in zip(on, off):
                changes.append(y[high] - y[low])
                if low != base:
                    contrasts[f"{high} minus {low}"] = changes[-1]
            contrasts[factor + " average"] = sum(changes) / 4
        contrasts["Prediction × damping at equal gains"] = (
            contrasts["E"] - contrasts["A"] - contrasts["C"]
        )
        for label, delta in contrasts.items():
            for seed, value in delta.items():
                differences.append((density, metric, label, seed, value))
            valid = delta.dropna()
            n = len(valid)
            mean = valid.mean()
            half = t.ppf(0.975, n - 1) * valid.sem() if n > 1 else np.nan
            rows.append(
                dict(
                    density=density,
                    metric=metric,
                    contrast=label,
                    baseline_mean=y.loc[valid.index, base].mean(),
                    variant_mean=(
                        y.loc[valid.index, label].mean()
                        if label in variants
                        else np.nan
                    ),
                    n=n,
                    mean_delta=mean,
                    low=mean - half,
                    high=mean + half,
                    positive=(valid > 0).sum(),
                    negative=(valid < 0).sum(),
                )
            )
stats = pd.DataFrame(rows)
stats.to_csv(ROOT / "intervals.csv", index=False)
diff = pd.DataFrame(
    differences, columns=["density", "metric", "contrast", "seed", "delta"]
)
diff.to_csv(ROOT / "paired.csv", index=False)

focus = stats[(stats.density == 40) & (stats.metric == metrics[0])].set_index(
    "contrast"
)
print(focus.round(4).to_string())

labels = [
    "A   Predictive braking",
    "B   Asymmetric gains",
    "C   Gradual damping",
    "D   Prediction + gains",
    "E   Prediction + damping¹",
    "F   Gains + damping",
    "Improved TOD   All three",
]
ink, blue, orange = "#193348", "#17658a", "#b44719"
plt.rcParams.update(
    {
        "font.size": 11,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "pdf.fonttype": 42,
    }
)
fig, ax = plt.subplots(figsize=(10, 5.8))
fig.subplots_adjust(left=0.31, right=0.95, top=0.79, bottom=0.23)
fig.text(
    0.04, 0.92, "Fuel consumption relative to Original TOD", fontsize=18, weight="bold"
)
fig.text(
    0.04,
    0.85,
    "40 vehicles/km   •   25% controlled   •   Dots show individual seed differences. Bars show paired 95% CIs.",
)
ax.axvline(0, color=ink, lw=1)
for i, name in enumerate(variants):
    r = focus.loc[name]
    values = diff[
        (diff.metric == metrics[0]) & (diff.density == 40) & (diff.contrast == name)
    ].delta.dropna()
    color = orange if name == "E" else blue
    ax.scatter(
        values, i + np.linspace(-0.16, 0.16, len(values)), color=color, alpha=0.32, s=22
    )
    ax.errorbar(
        r.mean_delta,
        i,
        xerr=r.high - r.mean_delta,
        fmt="D",
        color=color,
        capsize=5,
        lw=2,
    )
ax.set_yticks(
    range(7),
    [
        f"{label}  ({int(focus.loc[name, 'n'])})"
        for label, name in zip(labels, variants)
    ],
)
ax.invert_yaxis()
ax.set_xlabel("Change in L/100 km  (positive means more fuel)")
ax.grid(axis="x", alpha=0.2)
ax.tick_params(axis="y", length=0, pad=12)
fig.text(
    0.04,
    0.04,
    "¹ E reproduces the earlier improved controller with equal gains. Counts show valid pairs. C and F each had one collision.",
)
for ext in ["pdf", "png"]:
    fig.savefig(ROOT / ("fuel_40." + ext), dpi=200)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(12, 5.3), sharey=True)
fig.subplots_adjust(left=0.09, right=0.97, top=0.76, bottom=0.24, wspace=0.10)
fig.text(
    0.05,
    0.91,
    "The fuel effect changes with traffic density",
    fontsize=18,
    weight="bold",
)
fig.text(
    0.05,
    0.84,
    "Equal gains   •   25% controlled   •   Means and paired 95% confidence intervals across ten seeds",
)
for ax, (contrast, title, color) in zip(
    axes,
    [
        ("E", "Earlier improved controller vs. Original TOD", blue),
        ("E minus A", "Adding gradual damping to prediction", orange),
    ],
):
    series = stats[
        (stats.metric == metrics[0])
        & (stats.contrast == contrast)
        & (stats.density <= 120)
    ]
    assert (series.n == 10).all()
    ax.axhline(0, color=ink, lw=1)
    ax.errorbar(
        series.density,
        series.mean_delta,
        yerr=series.high - series.mean_delta,
        fmt="o-",
        color=color,
        capsize=4,
        lw=1.8,
    )
    ax.set_xticks(range(10, 121, 10))
    ax.set_xlabel("Density (vehicles/km)")
    ax.set_title(title, fontsize=12, pad=12)
    ax.grid(axis="y", alpha=0.2)
axes[0].set_ylabel("Change in L/100 km")
fig.text(
    0.05,
    0.045,
    "Distance-based comparisons omit near-gridlock at 130 vehicles/km and stopped traffic at 140 vehicles/km.",
)
for ext in ["pdf", "png"]:
    fig.savefig(ROOT / ("density." + ext), dpi=200)
plt.close(fig)
