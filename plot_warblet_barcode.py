#!/usr/bin/env python3
"""
Plot the black-and-white "barcode" view of the warblet scalogram (Canny edges)
with optional upchirp/downchirp line overlay.

Usage:
    python3 plot_warblet_barcode.py 2
    python3 plot_warblet_barcode.py --burst 4 --csv row_session.csv --out-dir row_full_outputs
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import row_full_analysis as rfa
from chirp_slope_analysis import get_edges_and_chirp_lines


def get_burst_scalogram(burst_index: int, csv_path: Path):
    """Load session, detect bursts, compute warblet scalogram for burst_index (1-based)."""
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

    t_seg = t_b - t_b[0]
    fs_b, dt_b = rfa.estimate_sampling_stats(t_seg)
    grid_b = rfa.make_default_grid(t_seg, fs_b)
    coeffs_b = rfa.warblet_transform(sig_b, t_seg, grid_b, dt_b)
    best_b, _ = rfa.dominant_slice(coeffs_b, grid_b)
    scalogram = np.abs(best_b).max(axis=0)
    time_axis = grid_b.centers
    freq_axis = grid_b.freqs
    return scalogram, time_axis, freq_axis


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Black-and-white warblet barcode (Canny edges) with chirp overlay"
    )
    parser.add_argument(
        "burst",
        type=int,
        nargs="?",
        default=2,
        help="Burst number (1-based), default 2",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("row_session.csv"),
        help="Session CSV with Timestamp and Clean_EMG",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("row_full_outputs"),
        help="Output directory for barcode PNG",
    )
    parser.add_argument(
        "--no-lines",
        action="store_true",
        help="Do not draw upchirp/downchirp overlay lines",
    )
    args = parser.parse_args()

    if not args.csv.is_file():
        raise SystemExit(f"CSV not found: {args.csv}")

    scalogram, time_axis, freq_axis = get_burst_scalogram(args.burst, args.csv)
    result, edges, extent, up_line_coords, down_line_coords = get_edges_and_chirp_lines(
        scalogram, time_axis, freq_axis
    )

    # Barcode: white = edges, black = background (invert so edges are white)
    # edges is 0 or 255 from Canny; display as 1 - edges/255 for barcode look
    barcode = 1.0 - (np.asarray(edges, dtype=float) / 255.0)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.imshow(
        barcode,
        aspect="auto",
        origin="lower",
        extent=extent,
        cmap="gray",
        interpolation="nearest",
    )
    if not args.no_lines:
        up_slope = result["upchirp_slope"]
        down_slope = result["downchirp_slope"]
        if up_line_coords is not None:
            ax.plot(
                up_line_coords[0], up_line_coords[1],
                color="black", linewidth=2, linestyle="-",
                label=f"Upchirp: {up_slope:+.1f} Hz/s",
            )
        if down_line_coords is not None:
            ax.plot(
                down_line_coords[0], down_line_coords[1],
                color="black", linewidth=2, linestyle="--",
                label=f"Downchirp: {down_slope:.1f} Hz/s",
            )
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.02, 1),
            frameon=True,
            facecolor="white",
            edgecolor="none",
        )

    ax.set_title("Canny edges with detected Upchirp / Downchirp lines")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    plt.tight_layout()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"burst_{args.burst:02d}_chirp_slopes_barcode.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    print(f"Burst {args.burst}: upchirp = {result['upchirp_slope']:.2f} Hz/s, downchirp = {result['downchirp_slope']:.2f} Hz/s")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
