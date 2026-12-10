
"""figs.py - Visualization functions for the simplified TF-IDF analysis."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

# Figure sizes in inches
COL1, COL2 = 3.5, 7.16

# Consistent colors for Spam and Ham
C = {
    "spam": "#D55E00",
    "ham": "#0072B2"
}

# Global plotting style
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [
        "Arial",
        "Helvetica",
        "Liberation Sans",
        "DejaVu Sans"
    ],
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 7,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.5,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})


def panel_label(ax, label):
    """Add a small panel label."""
    ax.text(
        -0.02,
        1.04,
        label,
        transform=ax.transAxes,
        fontsize=8,
        fontweight="bold"
    )


def fig1_class_distribution(n_raw, n_dedup):
    """
    Compare class distribution before and after deduplication.

    Parameters
    ----------
    n_raw : dict
        Message counts in the original dataset.
    n_dedup : dict
        Message counts in the deduplicated dataset.
    """

    fig, ax = plt.subplots(figsize=(COL1, 2.0))

    x = np.arange(2)
    width = 0.36

    totals = [
        sum(n_raw.values()),
        sum(n_dedup.values())
    ]

    for i, (label, color) in enumerate([
        ("ham", C["ham"]),
        ("spam", C["spam"])
    ]):

        values = [
            n_raw[label],
            n_dedup[label]
        ]

        bars = ax.bar(
            x + (i - 0.5) * width,
            values,
            width,
            color=color,
            label=label.capitalize()
        )

        for bar, value, total in zip(bars, values, totals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value,
                f"{value:,}\n({value / total:.1%})",
                ha="center",
                va="bottom",
                fontsize=6
            )

    ax.set_xticks(
        x,
        [
            f"Original (n = {totals[0]:,})",
            f"Deduplicated (n = {totals[1]:,})"
        ]
    )

    ax.set_ylabel("Number of messages")
    ax.set_ylim(0, max(n_raw.values()) * 1.25)

    ax.legend(frameon=False)

    fig.tight_layout()
    return fig


def fig2_top_terms(top):
    """
    Compare Mean TF-IDF values of the selected distinctive terms.

    Parameters
    ----------
    top : DataFrame
        Selected terms for Spam and Ham, containing:
        side, term, m_S, m_H, and delta.
    """

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(COL2, 3.2)
    )

    max_value = max(
        top["m_S"].max(),
        top["m_H"].max()
    ) * 1.1
    
    for ax, side, label in zip(axes, ("Spam", "Ham"), ("a", "b")):
        # Select terms belonging to the current group
        d = top[top["side"] == side].copy()

        # Reverse order so the highest-ranked term appears at the top
        d = d.iloc[::-1]

        y = np.arange(len(d))
        height = 0.38

        # Mean TF-IDF in Spam messages
        ax.barh(y + height / 2, d["m_S"], height, color=C["spam"], label="Spam")

        # Mean TF-IDF in Ham messages
        ax.barh(y - height / 2, d["m_H"], height, color=C["ham"], label="Ham")

        ax.set_yticks(y, d["term"])
        ax.set_xlabel("Mean TF-IDF")
        ax.set_xlim(0, max_value)

        rank_label = "Δ" if side == "Spam" else "−Δ"

        ax.set_title(
            f"{side}-side terms (ranked by {rank_label})",
            loc="center"
        )

        panel_label(ax, label)

    axes[0].legend(
        frameon=False,
        loc="lower right"
    )

    fig.tight_layout()
    return fig


def fig3_jaccard(spam_matrix, ham_matrix):
    """
    Display Jaccard Similarity matrices for Spam and Ham.

    Parameters
    ----------
    spam_matrix : DataFrame
        Jaccard Similarity matrix for Spam terms.
    ham_matrix : DataFrame
        Jaccard Similarity matrix for Ham terms.
    """

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(COL1 * 2, 2.8),
        constrained_layout=True
    )

    matrices = [
        (spam_matrix, "Spam", "a"),
        (ham_matrix, "Ham", "b")
    ]

    for ax, (matrix, group, label) in zip(axes, matrices):

        values = matrix.values

        im = ax.imshow(
            values,
            vmin=0,
            vmax=1,
            cmap="viridis"
        )

        # Configuration labels
        ax.set_xticks(
            np.arange(len(matrix.columns)),
            matrix.columns
        )

        ax.set_yticks(
            np.arange(len(matrix.index)),
            matrix.index
        )

        ax.set_xlabel("Preprocessing configuration")
        ax.set_ylabel("Preprocessing configuration")
        ax.set_title(group, loc="right")

        # Display similarity values inside each cell
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):

                value = values[i, j]

                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if value < 0.6 else "black"
                )

        panel_label(ax, label)

    # Shared color scale
    fig.colorbar(
        im,
        ax=axes,
        shrink=0.8,
        label="Jaccard Similarity"
    )

    return fig

def fig2_rq1_distinctiveness(top):
    """
    Cleveland Dot Plot for RQ1.

    Display the distinctive terms separately for Spam and Ham.
    Spam is ranked by delta.
    Ham is ranked by -delta.

    Parameters
    ----------
    top : DataFrame
        Contains side, term, and delta.
    """

    fig, axes = plt.subplots(1, 2, figsize=(COL2, 3.5))

    panels = [
        ("Spam", "spam", "Distinctiveness score (Δ)"),
        ("Ham", "ham", "Distinctiveness score (−Δ)")
    ]

    for ax, (side, color, xlabel), label in zip(axes, panels, ("a", "b")):
        # Select terms for the current group
        d = top[top["side"] == side].copy()

        # Calculate the distinctiveness score
        if side == "Spam":
            d["score"] = d["delta"]
        else:
            d["score"] = -d["delta"]

        # Rank from highest to lowest
        d = d.sort_values("score", ascending=False)

        y = np.arange(len(d))

        # Draw horizontal stems
        ax.hlines(y=y, xmin=0, xmax=d["score"], color=C[color], linewidth=1.2, alpha=0.65)

        # Draw dots
        ax.scatter(d["score"], y, color=C[color], s=22, zorder=3)

        # Display term labels
        ax.set_yticks(y)
        ax.set_yticklabels(d["term"])
        
        ax.invert_yaxis()

        # Independent scale for each group
        max_score = d["score"].max()

        # Set the same tick interval for both panels
        tick_interval = 0.01

        # Keep independent axis limits for each panel
        x_upper = np.ceil(max_score * 1.05 / tick_interval) * tick_interval
        ax.set_xlim(0, x_upper)

        # Set identical spacing between ticks
        ax.xaxis.set_major_locator(MultipleLocator(tick_interval))
        ax.set_xlabel(xlabel)
        ax.set_title(f"{side}-side distinctive terms", loc="center")

        ax.grid(axis="x", linestyle="--", alpha=0.3)

        panel_label(ax, label)
    fig.tight_layout()
    return fig

