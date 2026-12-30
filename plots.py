"""Shared plotting helpers (original code)."""
import numpy as np
import matplotlib.pyplot as plt

PALETTE = {"Control": "#4C78A8", "AD": "#E45756", "Incipient": "#F2B134",
           "Moderate": "#E8743B", "Severe": "#B2182B"}


def stamp_demo(fig, demo: bool):
    """Watermark figures made from synthetic data so they cannot be mistaken for results."""
    if demo:
        fig.text(0.5, 0.5, "SYNTHETIC DEMO\nNOT REAL DATA", ha="center", va="center",
                 fontsize=34, color="grey", alpha=0.25, rotation=30)


def plot_enrichment(df_up, df_down, top=8, term_col="Term", p_col="Adjusted P-value"):
    """Horizontal bars of -log10(adjusted p) for the top terms of two gene lists."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, df, title, colour in ((axes[0], df_down, "Lower in AD", PALETTE["Control"]),
                                  (axes[1], df_up, "Higher in AD", PALETTE["AD"])):
        if df is None or len(df) == 0:
            ax.text(0.5, 0.5, "no enrichment result", ha="center", va="center"); ax.axis("off")
            ax.set_title(title); continue
        d = df.sort_values(p_col).head(top).iloc[::-1]
        labels = [t if len(t) < 45 else t[:42] + "..." for t in d[term_col]]
        ax.barh(labels, -np.log10(d[p_col].astype(float)), color=colour)
        ax.axvline(-np.log10(0.05), ls="--", c="k", lw=0.8)
        ax.set_xlabel("-log10(adjusted p)"); ax.set_title(title)
    fig.tight_layout()
    return fig
