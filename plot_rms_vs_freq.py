#!/usr/bin/env python3
"""Scatter plot of peak_rms vs warblet_peak_freq_hz with a line of best fit."""

import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


def main():
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <path_to_burst_summary.csv>")
        sys.exit(1)

    csv_path = Path(sys.argv[1])
    if not csv_path.exists():
        print(f"File not found: {csv_path}")
        sys.exit(1)

    df = pd.read_csv(csv_path)

    x = df["peak_rms"].values
    y = df["warblet_peak_freq_hz"].values

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.scatter(x, y, color="#2196F3", s=70, zorder=3, edgecolors="white", linewidths=0.5)

    m, b = np.polyfit(x, y, 1)
    x_fit = np.linspace(x.min(), x.max(), 100)
    ax.plot(x_fit, m * x_fit + b, color="#FF5722", linestyle="--", alpha=0.7,
            label=f"fit: y = {m:.2f}x + {b:.1f}")

    for _, row in df.iterrows():
        ax.annotate(f'{int(row["burst_index"])}',
                     (row["peak_rms"], row["warblet_peak_freq_hz"]),
                     textcoords="offset points", xytext=(6, 6), fontsize=8, alpha=0.7)

    ax.set_xlabel("Peak RMS (µV)", fontsize=12)
    ax.set_ylabel("Warblet Peak Freq (Hz)", fontsize=12)
    ax.set_title("Peak RMS vs Warblet Peak Frequency", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out_path = csv_path.parent / "rms_vs_freq.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved plot to {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
