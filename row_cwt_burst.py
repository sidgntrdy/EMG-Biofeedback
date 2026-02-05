#!/usr/bin/env python3
"""
Generate a burst-local CWT plot (Mexican hat/Ricker) for row_session_hp.csv.

This replicates the style of the example heatmap:
- Detect bursts via RMS thresholding/merging.
- Extract a chosen burst.
- Compute a CWT over scales 1..30 (low scale = high freq).
- Plot magnitude with scale on the y-axis and time on x-axis.

Usage:
    python3 row_cwt_burst.py --burst-index 2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def ricker_wavelet(width: int) -> np.ndarray:
    """Ricker (Mexican hat) wavelet of given width (samples)."""
    if width < 1:
        width = 1
    points = np.arange(0, width) - (width - 1) / 2
    sigma = width / np.sqrt(2)
    xsq = points ** 2
    norm = 2.0 / (np.sqrt(3 * sigma) * np.pi ** 0.25)
    wave = norm * (1 - xsq / sigma ** 2) * np.exp(-xsq / (2 * sigma ** 2))
    return wave


def cwt_ricker(signal: np.ndarray, widths: np.ndarray) -> np.ndarray:
    """Compute Ricker CWT (scales x time)."""
    coeffs = np.empty((widths.size, signal.size), dtype=float)
    for i, w in enumerate(widths):
        wave = ricker_wavelet(int(w))
        coeffs[i] = np.convolve(signal, wave[::-1], mode="same")
    return coeffs


def detect_bursts(signal: np.ndarray, fs: float, window_s: float = 0.08, z: float = 1.0, merge_gap_s: float = 0.25):
    """Return list of (start_idx, end_idx) burst ranges."""
    win = max(1, int(window_s * fs))
    rms = pd.Series(signal).rolling(window=win, center=True).std().fillna(0.0).to_numpy()
    thresh = rms.mean() + z * rms.std()
    is_burst = rms > thresh
    gap = max(1, int(merge_gap_s * fs))
    merged = ndimage.binary_closing(is_burst, structure=np.ones(gap))
    diff = np.diff(merged.astype(int), prepend=0)
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    if merged[-1]:
        ends = np.append(ends, len(merged) - 1)
    return list(zip(starts, ends))


def plot_cwt(burst_data: np.ndarray, fs: float, widths: np.ndarray, out_path: Path, title: str) -> None:
    cwt_matrix = cwt_ricker(burst_data, widths)
    mag = np.abs(cwt_matrix)
    t = np.linspace(0, burst_data.size / fs, burst_data.size)

    plt.figure(figsize=(10, 5))
    extent = [t[0], t[-1], widths[-1], widths[0]]  # lower scale = high freq at top
    plt.imshow(
        mag,
        aspect="auto",
        origin="upper",
        extent=extent,
        cmap="jet",
    )
    plt.colorbar(label="Magnitude")
    plt.xlabel("Time (s)")
    plt.ylabel("Scale (Lower=High Freq)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-burst CWT plot for rowing data.")
    parser.add_argument("--input", default="row_session_hp.csv", help="High-passed rowing CSV.")
    parser.add_argument("--burst-index", type=int, default=2, help="Zero-based burst index to plot.")
    parser.add_argument("--full-signal", action="store_true", help="Plot CWT over the entire signal (ignore bursts).")
    parser.add_argument("--output", default="row_burst_cwt.png", help="Output PNG path.")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    if "Clean_HP" not in df.columns or "Timestamp" not in df.columns:
        raise KeyError(f"{args.input} must include columns Timestamp and Clean_HP")

    sig = df["Clean_HP"].to_numpy(dtype=float)
    ts = df["Timestamp"].to_numpy(dtype=float)
    fs = 1.0 / np.mean(np.diff(ts))

    if args.full_signal:
        burst_data = sig
        title = "Full-signal CWT (Rowing)"
    else:
        bursts = detect_bursts(sig, fs)
        if not bursts or args.burst_index >= len(bursts):
            raise IndexError(f"Requested burst {args.burst_index}, but only {len(bursts)} bursts found.")
        start, end = bursts[args.burst_index]
        burst_data = sig[start:end]
        title = f"Burst {args.burst_index:02d} CWT (Rowing)"

    widths = np.arange(1, 31)  # scales

    out_path = Path(args.output)
    plot_cwt(burst_data, fs, widths, out_path, title)
    print(f"Saved CWT plot to {out_path}")


if __name__ == "__main__":
    main()
