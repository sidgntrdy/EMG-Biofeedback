#!/usr/bin/env python3
"""
Load a specific burst from the rowing session, compute its warblet scalogram,
run chirp slope analysis, and save the overlay plot.

Usage:
    python3 plot_burst_chirp_slopes.py 2
    python3 plot_burst_chirp_slopes.py --burst 4 --csv row_session.csv --out-dir row_full_outputs
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import row_full_analysis as rfa
from chirp_slope_analysis import analyze_chirp_slopes


def get_burst_scalogram(burst_index: int, csv_path: Path):
    """
    Load session data, detect bursts, and compute the warblet scalogram for burst_index (1-based).
    Returns (scalogram, time_axis, freq_axis) for use with analyze_chirp_slopes.
    """
    df = pd.read_csv(csv_path)
    if "Timestamp" not in df.columns or "Clean_EMG" not in df.columns:
        raise KeyError(f"{csv_path} must contain Timestamp and Clean_EMG columns")

    times = df["Timestamp"].to_numpy(dtype=float)
    times = times - times[0]
    fs, _ = rfa.estimate_sampling_stats(times)
    raw = df["Clean_EMG"].to_numpy(dtype=float)
    cleaned = rfa.clean_signal(raw, fs)
    signal = cleaned - np.mean(cleaned)

    bursts = rfa.detect_bursts(
        signal, times, fs,
        rms_window_s=0.08, z_thresh=4.0, min_gap_s=0.25, min_duration_s=0.10,
    )
    if not bursts:
        raise RuntimeError("No bursts detected; adjust thresholds or check data.")

    if burst_index < 1 or burst_index > len(bursts):
        raise ValueError(
            f"Burst index must be 1..{len(bursts)} (got {burst_index}). "
            f"Detected {len(bursts)} bursts."
        )

    b = bursts[burst_index - 1]
    mask = (times >= b.start) & (times <= b.end)
    sig_b = signal[mask]
    t_b = times[mask]
    if sig_b.size == 0:
        raise RuntimeError(f"Burst {burst_index} has no samples.")

    # Zero-centered time for this burst
    t_seg = t_b - t_b[0]
    fs_b, dt_b = rfa.estimate_sampling_stats(t_seg)
    grid_b = rfa.make_default_grid(t_seg, fs_b)
    coeffs_b = rfa.warblet_transform(sig_b, t_seg, grid_b, dt_b)
    best_b, _ = rfa.dominant_slice(coeffs_b, grid_b)
    # Scalogram: (n_freq, n_time), same as in plot_warblet
    scalogram = np.abs(best_b).max(axis=0)
    time_axis = grid_b.centers
    freq_axis = grid_b.freqs
    return scalogram, time_axis, freq_axis


def main() -> None:
    parser = argparse.ArgumentParser(description="Chirp slope analysis for a specific burst")
    parser.add_argument(
        "burst",
        type=int,
        nargs="?",
        default=2,
        help="Burst number (1-based), e.g. 2 for second burst (default: 2)",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("row_session.csv"),
        help="Session CSV with Timestamp and Clean_EMG (default: row_session.csv)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("row_full_outputs"),
        help="Directory for output plot (default: row_full_outputs)",
    )
    args = parser.parse_args()

    if not args.csv.is_file():
        raise SystemExit(f"CSV not found: {args.csv}")

    scalogram, time_axis, freq_axis = get_burst_scalogram(args.burst, args.csv)
    result, fig = analyze_chirp_slopes(scalogram, time_axis, freq_axis)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"burst_{args.burst:02d}_chirp_slopes.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    print(f"Burst {args.burst}: upchirp_slope = {result['upchirp_slope']:.2f} Hz/s, downchirp_slope = {result['downchirp_slope']:.2f} Hz/s")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
