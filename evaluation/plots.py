"""Static figures (PNG) for reports and the presentation.

Colours: a single-hue blue ramp for confusion matrices (magnitude) and fixed
categorical slots for model series (identity), always in the same order so a
model keeps its colour across figures.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list("seq_blue", ["#ffffff", "#d6e6fa", "#8fbcef", "#257de0", "#0b3f80"])

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 160,
})


def short(name: str) -> str:
    """Readable class label: 'Tomato__Tomato_YellowLeaf__Curl_Virus' -> 'Tomato: YellowLeaf Curl Virus'."""
    n = name.replace("Corn_(maize)", "Corn").replace("Pepper__bell", "Pepper")
    for sep in ("___", "__", "_"):
        if sep in n:
            crop, rest = n.split(sep, 1)
            rest = rest.replace(crop + "_", "").replace("__", " ").replace("_", " ").strip()
            return f"{crop}: {rest}"
    return n


def plot_confusion(cm: pd.DataFrame, path: str | Path, title: str, normalize: bool = True) -> None:
    labels = [short(c) for c in cm.index]
    values = cm.to_numpy(dtype=float)
    if normalize:
        rows = values.sum(axis=1, keepdims=True)
        values = np.divide(values, rows, out=np.zeros_like(values), where=rows > 0)
    k = len(labels)
    size = max(5.0, 0.38 * k + 2.5)
    fig, ax = plt.subplots(figsize=(size + 1.0, size))
    im = ax.imshow(values, cmap=BLUES, vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(k), labels, rotation=90)
    ax.set_yticks(range(k), labels)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    ax.set_title(title, loc="left", color=TEXT)
    raw = cm.to_numpy()
    for i in range(k):
        for j in range(k):
            if raw[i, j] == 0:
                continue
            txt = f"{values[i, j]:.2f}" if normalize else str(raw[i, j])
            if normalize and values[i, j] < 0.01:
                continue
            ax.text(j, i, txt, ha="center", va="center", fontsize=6,
                    color="#ffffff" if values[i, j] > 0.55 else TEXT)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Share of true class (row-normalised)" if normalize else "Images")
    cb.outline.set_visible(False)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_per_class_metric(tables: dict[str, pd.DataFrame], path: str | Path,
                          metric: str = "f1", title: str | None = None) -> None:
    """Grouped horizontal bars, one group per class, one bar per model (max 8)."""
    names = list(tables)[:8]
    classes = list(tables[names[0]]["class"])
    k, m = len(classes), len(names)
    h = 0.8 / m
    fig, ax = plt.subplots(figsize=(7.5, max(3.0, 0.32 * k * max(1, m / 2) + 1.2)))
    y = np.arange(k)
    for i, name in enumerate(names):
        vals = tables[name].set_index("class").reindex(classes)[metric].to_numpy()
        ax.barh(y + (i - (m - 1) / 2) * h, vals, height=h * 0.85, color=SERIES[i], label=name)
    ax.set_yticks(y, [short(c) for c in classes])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_xlabel(metric.upper() if len(metric) < 4 else metric.replace("_", " ").title())
    ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    if m > 1:
        ax.legend(loc="lower right", frameon=False)
    ax.set_title(title or f"Per-class {metric}", loc="left", color=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_domain_gap(per_class: pd.DataFrame, path: str | Path, title: str) -> None:
    """Dumbbell: per-class F1 on PlantVillage (controlled) vs PlantDoc (real-world)."""
    df = per_class.sort_values("f1_gap", ascending=False).reset_index(drop=True)
    k = len(df)
    fig, ax = plt.subplots(figsize=(7.5, max(3.0, 0.3 * k + 1.2)))
    y = np.arange(k)
    ax.hlines(y, df["f1_external"], df["f1_internal"], color=GRID, linewidth=2, zorder=1)
    ax.scatter(df["f1_internal"], y, s=36, color=SERIES[0], label="PlantVillage test (controlled)",
               zorder=2, edgecolor="#ffffff", linewidth=1.5)
    ax.scatter(df["f1_external"], y, s=36, color=SERIES[1], label="PlantDoc (real-world)",
               zorder=3, edgecolor="#ffffff", linewidth=1.5)
    labels = [f"{short(c)}  (n={int(n)})" for c, n in zip(df["class"], df["support_external"])]
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("F1 score")
    ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.legend(loc="lower left", frameon=False, bbox_to_anchor=(0, 1.0), ncol=2)
    ax.set_title(title, loc="left", color=TEXT, pad=22)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
