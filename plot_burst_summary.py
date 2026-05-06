#!/usr/bin/env python3
"""Plot peak_rms and warblet_peak_freq_hz per burst from a burst_summary.csv."""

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

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    color_rms = "#2196F3"
    color_freq = "#FF5722"
    x = df["burst_index"].values

    ax1.scatter(x, df["peak_rms"], color=color_rms, s=60, zorder=3)
    m1, b1 = np.polyfit(x, df["peak_rms"], 1)
    ax1.plot(x, m1 * x + b1, color=color_rms, alpha=0.6, linestyle="--",
             label=f"fit: {m1:+.1f}x + {b1:.0f}")
    ax1.set_ylabel("Peak RMS (µV)", fontsize=12)
    ax1.set_title("Peak RMS per Burst", fontsize=13, fontweight="bold")
    ax1.legend(fontsize=10)
    ax1.grid(alpha=0.3)

    ax2.scatter(x, df["warblet_peak_freq_hz"], color=color_freq, s=60, zorder=3)
    m2, b2 = np.polyfit(x, df["warblet_peak_freq_hz"], 1)
    ax2.plot(x, m2 * x + b2, color=color_freq, alpha=0.6, linestyle="--",
             label=f"fit: {m2:+.1f}x + {b2:.0f}")
    ax2.set_ylabel("Warblet Peak Freq (Hz)", fontsize=12)
    ax2.set_xlabel("Burst Index", fontsize=12)
    ax2.set_title("Warblet Peak Frequency per Burst", fontsize=13, fontweight="bold")
    ax2.set_xticks(x)
    ax2.legend(fontsize=10)
    ax2.grid(alpha=0.3)

    fig.suptitle(csv_path.stem, fontsize=14, y=1.01)
    fig.tight_layout()

    out_path = csv_path.parent / "burst_rms_freq.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved plot to {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
