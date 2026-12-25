# core/plots.py
"""Matplotlib charts. Har function ek Figure wapis karta hai.
Frontend (app.py) sirf in functions ko bulata hai, drawing ka code yahan hai."""

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from core.cleaning import TARGET

COLORS = {0: "#4C78A8", 1: "#E45756"}
LABELS = {0: "No diabetes", 1: "Diabetes"}


def _new_fig(size=(7, 4.2)):
    fig = Figure(figsize=size)
    return fig, fig.subplots()


def histogram(df, column, bins=30):
    """Chart 1: Histogram. density=True taake chhoti class bhi nazar aaye."""
    fig, ax = _new_fig()
    for v in (0, 1):
        ax.hist(df.loc[df[TARGET] == v, column], bins=bins, alpha=0.6,
                color=COLORS[v], label=LABELS[v], density=True)
    ax.set_title(f"Distribution of {column} by diabetes status")
    ax.set_xlabel(column)
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    return fig


def bar_rate(df, column):
    """Chart 2: Bar chart. Har category mein diabetes ka %."""
    rates = (df.groupby(column)[TARGET].mean() * 100).sort_values(ascending=False)
    overall = df[TARGET].mean() * 100
    fig, ax = _new_fig()
    ax.bar(rates.index.astype(str), rates.values, color="#4C78A8",
           label="Diabetes rate in group (%)")
    ax.axhline(overall, color="#E45756", linestyle="--",
               label=f"Overall rate ({overall:.1f}%)")
    ax.set_title(f"Diabetes rate by {column}")
    ax.set_xlabel(column)
    ax.set_ylabel("Diabetes rate (%)")
    ax.tick_params(axis="x", rotation=30)
    ax.legend()
    fig.tight_layout()
    return fig


def scatter(df, x, y, sample=3000):
    """Chart 3: Scatter plot. Tez chalne ke liye sirf sample dikhate hain."""
    data = df.sample(min(sample, len(df)), random_state=0)
    fig, ax = _new_fig()
    for v in (0, 1):
        part = data[data[TARGET] == v]
        ax.scatter(part[x], part[y], s=10, alpha=0.5,
                   color=COLORS[v], label=LABELS[v])
    ax.set_title(f"{y} vs {x} (sample of {len(data):,} rows)")
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.legend()
    fig.tight_layout()
    return fig


def boxplot(df, column):
    """Chart 4: Box plot. Median, quartiles aur outliers."""
    fig, ax = _new_fig()
    data = [df.loc[df[TARGET] == v, column] for v in (0, 1)]
    bp = ax.boxplot(data, patch_artist=True)
    for patch, v in zip(bp["boxes"], (0, 1)):
        patch.set_facecolor(COLORS[v])
        patch.set_alpha(0.7)
    ax.set_xticks([1, 2])
    ax.set_xticklabels([LABELS[0], LABELS[1]])
    ax.set_title(f"{column} by diabetes status")
    ax.set_xlabel("Group")
    ax.set_ylabel(column)
    ax.legend(handles=[Patch(color=COLORS[v], label=LABELS[v]) for v in (0, 1)])
    fig.tight_layout()
    return fig


def heatmap(corr):
    """Chart 5: Correlation heatmap."""
    fig, ax = _new_fig((7, 5.2))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    names = list(corr.columns)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticklabels(names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_title("Correlation heatmap")
    ax.set_xlabel("Features")
    ax.set_ylabel("Features")
    fig.colorbar(im, ax=ax, label="Correlation")
    fig.tight_layout()
    return fig


def pie(class_balance):
    """Chart 6: Pie chart. Target ki taqseem."""
    cb = class_balance.sort_index()
    fig, ax = _new_fig((5, 4.2))
    ax.pie(cb["count"], colors=[COLORS[i] for i in cb.index],
           autopct="%1.1f%%", startangle=90)
    ax.set_title("Class balance (target = diabetes)")
    ax.legend(labels=[LABELS[i] for i in cb.index], loc="lower right")
    fig.tight_layout()
    return fig


def confusion_matrix_plot(cm):
    """Model ki ghaltiyan: andar ke numbers dekhein."""
    fig, ax = _new_fig((5, 4.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["No diabetes", "Diabetes"])
    ax.set_yticklabels(["No diabetes", "Diabetes"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i][j]:,}", ha="center", va="center",
                    color="white" if cm[i][j] > np.max(cm) / 2 else "black", fontsize=12)
    ax.set_title("Confusion matrix (test set)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.colorbar(im, ax=ax, label="Patients")
    fig.tight_layout()
    return fig


def feature_importance_plot(coefs):
    """Model ke coefficients: positive = risk barhata hai."""
    coefs = coefs.sort_values()
    fig, ax = _new_fig((7, 5))
    ax.barh(coefs.index, coefs.values,
            color=[COLORS[1] if c > 0 else COLORS[0] for c in coefs.values])
    ax.set_title("Model coefficients (after scaling)")
    ax.set_xlabel("Coefficient")
    ax.set_ylabel("Feature")
    ax.legend(handles=[Patch(color=COLORS[1], label="Raises risk"),
                       Patch(color=COLORS[0], label="Lowers risk")])
    fig.tight_layout()
    return fig