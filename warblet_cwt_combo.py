#!/usr/bin/env python3
"""
Generate both warblet and CWT plots for full signal and a chosen burst.

Defaults target rowing data (row_session_hp.csv, Clean_HP):
- Full-signal warblet heatmap (dominant-chirp collapse) and full-signal CWT.
- Burst selection via RMS+MAD detector; per-burst warblet and Ricker CWT.

Usage:
    python3 warblet_cwt_combo.py \
        --input row_session_hp.csv \
        --signal-column Clean_HP \
        --timestamp-column Timestamp \
        --burst-index 2 \
        --output-dir combo_output
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import warblet_burst_analysis as wba
import warblet_transform as wt


def ricker_wavelet(width: int) -> np.ndarray:
    width = max(1, int(width))
    points = np.arange(0, width) - (width - 1) / 2
    sigma = width / np.sqrt(2)
    xsq = points ** 2
    norm = 2.0 / (np.sqrt(3 * sigma) * np.pi ** 0.25)
    return norm * (1 - xsq / sigma ** 2) * np.exp(-xsq / (2 * sigma ** 2))


def cwt_ricker(signal: np.ndarray, widths: np.ndarray) -> np.ndarray:
    coeffs = np.empty((widths.size, signal.size), dtype=float)
    for i, w in enumerate(widths):
        wave = ricker_wavelet(int(w))
        coeffs[i] = np.convolve(signal, wave[::-1], mode="same")
    return coeffs


def plot_cwt(times: np.ndarray, signal: np.ndarray, out_path: Path, title: str) -> None:
    dt = float(np.median(np.diff(times)))
    freqs = np.linspace(5.0, 100.0, num=48)
    widths = np.linspace(1, 30, num=freqs.size)  # map roughly high freq -> low width
    coeffs = cwt_ricker(signal, widths)
    mag = np.abs(coeffs)

    plt.figure(figsize=(10, 5))
    extent = [times[0], times[-1], widths[-1], widths[0]]  # lower scale = higher freq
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


def plot_warblet(times: np.ndarray, signal: np.ndarray, out_path: Path, title: str) -> None:
    fs, dt = wt.estimate_sampling_stats(times)
    grid = wt.make_default_grid(times, fs)
    coeffs = wt.warblet_transform(signal, times, grid, dt)
    best_coeff, _ = wt.dominant_slice(coeffs, grid)
    mag = np.abs(best_coeff).max(axis=0)  # collapse sigma: (freq, center)

    plt.figure(figsize=(10, 4))
    extent = [grid.centers[0], grid.centers[-1], grid.freqs[0], grid.freqs[-1]]
    plt.imshow(
        mag,
        aspect="auto",
        origin="lower",
        extent=extent,
        cmap="magma",
    )
    plt.colorbar(label="|warblet coeff|")
    plt.xlabel("Time center (s)")
    plt.ylabel("Frequency (Hz)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def slice_burst(signal: np.ndarray, times: np.ndarray, burst: wba.Burst) -> tuple[np.ndarray, np.ndarray]:
    mask = (times >= burst.start) & (times <= burst.end)
    sig = signal[mask]
    t = times[mask]
    if t.size == 0:
        return np.array([]), np.array([])
    return sig, t - t[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Combined warblet + CWT plots for full signal and a burst.")
    parser.add_argument("--input", default="row_session_hp.csv", help="CSV with Timestamp and signal.")
    parser.add_argument("--signal-column", default="Clean_HP", help="Signal column.")
    parser.add_argument("--timestamp-column", default="Timestamp", help="Timestamp column.")
    parser.add_argument("--burst-index", type=int, default=2, help="Zero-based burst index.")
    parser.add_argument("--output-dir", default="combo_output", help="Output directory.")
    parser.add_argument("--rms-window", type=float, default=0.08, help="Burst detection RMS window (s).")
    parser.add_argument("--z-threshold", type=float, default=3.0, help="Burst detection z threshold.")
    parser.add_argument("--min-gap", type=float, default=0.25, help="Merge gap between bursts (s).")
    parser.add_argument("--min-duration", type=float, default=0.05, help="Minimum burst duration (s).")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    if args.timestamp_column not in df.columns or args.signal_column not in df.columns:
        raise KeyError(f"Expected columns {args.timestamp_column} and {args.signal_column}")

    times = df[args.timestamp_column].to_numpy(dtype=float)
    signal = df[args.signal_column].to_numpy(dtype=float)
    times = times - times[0]
    signal = signal - np.mean(signal)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Full-signal plots.
    plot_warblet(times, signal, out_dir / "full_warblet.png", "Full-signal Warblet")
    plot_cwt(times, signal, out_dir / "full_cwt.png", "Full-signal CWT (Ricker)")

    # Bursts.
    fs, _ = wt.estimate_sampling_stats(times)
    bursts = wba.detect_bursts(
        signal=signal,
        times=times,
        fs=fs,
        rms_window_s=args.rms_window,
        z_thresh=args.z_threshold,
        min_gap_s=args.min_gap,
        min_duration_s=args.min_duration,
    )
    if not bursts or args.burst_index >= len(bursts):
        raise IndexError(f"Requested burst {args.burst_index}, but only {len(bursts)} bursts found.")
    burst = bursts[args.burst_index]
    b_sig, b_t = slice_burst(signal, times, burst)
    if b_sig.size == 0:
        raise RuntimeError("Empty burst slice.")

    plot_warblet(b_t, b_sig, out_dir / f"burst_{args.burst_index:02d}_warblet.png", f"Burst {args.burst_index:02d} Warblet")
    plot_cwt(b_t, b_sig, out_dir / f"burst_{args.burst_index:02d}_cwt.png", f"Burst {args.burst_index:02d} CWT (Ricker)")
    print(f"Saved plots to {out_dir}")


if __name__ == "__main__":
    main()
