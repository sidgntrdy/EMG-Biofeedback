#!/usr/bin/env python3
"""
Burst-focused warblet analysis for EMG data.

Steps:
1) Detect high-energy bursts with an RMS-based detector.
2) For each burst, run a localized warblet transform (using warblet_transform.py helpers).
3) Extract a dominant ridge (freq/chirp vs time) and emit a summary table.
4) Save per-burst heatmaps and an overview plot.

Usage:
    python3 warblet_burst_analysis.py \
        --input emg_session.csv \
        --signal-column Clean_EMG \
        --timestamp-column Timestamp \
        --output-dir burst_analysis \
        --preview
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

import warblet_transform as wt


def sliding_rms(signal: np.ndarray, window_samples: int) -> tuple[np.ndarray, np.ndarray]:
    """Return RMS over a sliding window and the aligned sample indices."""
    window_samples = max(1, int(window_samples))
    if window_samples == 1:
        return np.abs(signal), np.arange(signal.size)
    kernel = np.ones(window_samples) / float(window_samples)
    power = np.convolve(signal ** 2, kernel, mode="valid")
    rms = np.sqrt(power)
    idx = np.arange(window_samples - 1, window_samples - 1 + rms.size)
    return rms, idx


@dataclass
class Burst:
    start: float
    end: float
    peak_time: float
    peak_rms: float


def detect_bursts(
    signal: np.ndarray,
    times: np.ndarray,
    fs: float,
    rms_window_s: float = 0.05,
    z_thresh: float = 3.0,
    min_gap_s: float = 0.1,
    min_duration_s: float = 0.05,
) -> List[Burst]:
    """
    Simple RMS + MAD threshold detector. Returns burst intervals in seconds.
    """
    win = max(1, int(round(fs * rms_window_s)))
    rms, rms_idx = sliding_rms(signal, win)
    rms_times = times[rms_idx]

    med = float(np.median(rms))
    mad = float(np.median(np.abs(rms - med)))
    mad = mad if mad > 1e-12 else 1e-12
    z = (rms - med) / (1.4826 * mad)
    active = z > z_thresh
    if not np.any(active):
        return []

    intervals: list[tuple[int, int]] = []
    start = None
    for i, flag in enumerate(active):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            intervals.append((start, i - 1))
            start = None
    if start is not None:
        intervals.append((start, active.size - 1))

    # Merge close intervals.
    merged: list[list[int]] = []
    for s, e in intervals:
        if not merged:
            merged.append([s, e])
            continue
        prev_s, prev_e = merged[-1]
        if rms_times[s] - rms_times[prev_e] < min_gap_s:
            merged[-1][1] = e
        else:
            merged.append([s, e])

    bursts: List[Burst] = []
    for s, e in merged:
        t0, t1 = rms_times[s], rms_times[e]
        if t1 - t0 < min_duration_s:
            continue
        peak_rel = np.argmax(rms[s : e + 1])
        peak_idx = s + peak_rel
        bursts.append(Burst(start=t0, end=t1, peak_time=rms_times[peak_idx], peak_rms=float(rms[peak_idx])))
    return bursts


def slice_segment(signal: np.ndarray, times: np.ndarray, start: float, end: float, pad: float = 0.25) -> tuple[np.ndarray, np.ndarray, float]:
    """Slice a segment with padding and return zero-referenced times plus the absolute offset."""
    mask = (times >= start - pad) & (times <= end + pad)
    seg_sig = signal[mask]
    seg_times = times[mask]
    if seg_times.size == 0:
        return np.array([]), np.array([]), start
    offset = seg_times[0]
    return seg_sig, seg_times - offset, offset


def ridge_from_coeff(best_coeff: np.ndarray, chirp_grid: np.ndarray, freqs: np.ndarray, centers: np.ndarray):
    """
    Extract ridge by picking the (sigma, freq) pair with max magnitude per center.
    Returns ridge_freqs, ridge_chirps, ridge_mags.
    """
    mag = np.abs(best_coeff)  # (sigma, freq, center)
    sigs, frs, cts = mag.shape
    flat = mag.reshape(sigs * frs, cts)
    flat_idx = np.argmax(flat, axis=0)
    sigma_idx, freq_idx = np.divmod(flat_idx, frs)
    ridge_freqs = freqs[freq_idx]
    ridge_mags = flat[flat_idx, np.arange(cts)]
    ridge_chirps = chirp_grid[sigma_idx, freq_idx, np.arange(cts)]
    return ridge_freqs, ridge_chirps, ridge_mags


def analyze_burst(signal: np.ndarray, times: np.ndarray, burst: Burst, output_dir: Path | None, idx: int) -> dict:
    seg_sig, seg_times, offset = slice_segment(signal, times, burst.start, burst.end)
    if seg_sig.size < 8:
        return {}
    fs, dt = wt.estimate_sampling_stats(seg_times)
    grid = wt.make_default_grid(seg_times, fs)
    coeffs = wt.warblet_transform(seg_sig, seg_times, grid, dt)
    best_coeff, aux = wt.dominant_slice(coeffs, grid)

    ridge_freqs, ridge_chirps, ridge_mags = ridge_from_coeff(best_coeff, aux["best_chirp_per_bin"], grid.freqs, grid.centers)
    mag_sigma = np.abs(best_coeff).max(axis=0)  # (freq, center)
    peak_mag = float(mag_sigma.max())

    summary = {
        "burst_index": idx,
        "onset_s": burst.start,
        "offset_s": burst.end,
        "duration_s": burst.end - burst.start,
        "peak_rms": burst.peak_rms,
        "ridge_median_freq_hz": float(np.median(ridge_freqs)),
        "ridge_peak_freq_hz": float(ridge_freqs[np.argmax(ridge_mags)]),
        "ridge_median_chirp_hz_per_s": float(np.median(ridge_chirps)),
        "max_coeff_mag": peak_mag,
    }

    if output_dir is not None:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception:
            output_dir = None
        else:
            extent = [grid.centers[0] + offset, grid.centers[-1] + offset, grid.freqs[0], grid.freqs[-1]]
            plt.figure(figsize=(8, 4))
            plt.imshow(
                mag_sigma,
                aspect="auto",
                origin="lower",
                extent=extent,
                cmap="magma",
            )
            plt.colorbar(label="|warblet coeff|")
            plt.xlabel("Time (s)")
            plt.ylabel("Frequency (Hz)")
            # Ridge overlay.
            plt.plot(grid.centers + offset, ridge_freqs, color="cyan", linewidth=1.5, label="ridge")
            plt.title(f"Burst {idx}: {burst.start:.2f}s-{burst.end:.2f}s")
            plt.legend(loc="upper right")
            plt.tight_layout()
            fname = output_dir / f"burst_{idx:02d}_warblet.png"
            plt.savefig(fname, dpi=150)
            plt.close()
            summary["preview_path"] = str(fname)
    return summary


def overview_plot(times: np.ndarray, signal: np.ndarray, bursts: List[Burst], output_dir: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    rel_t = times - times[0]
    plt.figure(figsize=(10, 3))
    plt.plot(rel_t, signal, linewidth=1.0, color="k", label="signal")
    for b in bursts:
        plt.axvspan(b.start - times[0], b.end - times[0], color="orange", alpha=0.25)
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude (ADC counts)")
    plt.title("Detected bursts")
    plt.tight_layout()
    plt.savefig(output_dir / "bursts_overview.png", dpi=150)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect EMG bursts and run per-burst warblet ridge analysis.")
    parser.add_argument("--input", default="emg_session.csv", help="CSV file with EMG data.")
    parser.add_argument("--signal-column", default="Clean_EMG", help="Column to analyze.")
    parser.add_argument("--timestamp-column", default="Timestamp", help="Timestamp column (seconds).")
    parser.add_argument("--output-dir", default="burst_analysis", help="Directory for plots and summary.")
    parser.add_argument("--rms-window", type=float, default=0.05, help="RMS window in seconds.")
    parser.add_argument("--z-threshold", type=float, default=3.0, help="Z threshold on RMS (MAD scaled).")
    parser.add_argument("--min-gap", type=float, default=0.1, help="Merge bursts separated by less than this gap (s).")
    parser.add_argument("--min-duration", type=float, default=0.05, help="Minimum burst duration (s).")
    parser.add_argument("--no-plots", action="store_true", help="Skip saving plots.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.input)
    if args.timestamp_column not in df.columns:
        raise KeyError(f"Missing timestamp column '{args.timestamp_column}'")
    if args.signal_column not in df.columns:
        raise KeyError(f"Missing signal column '{args.signal_column}'")

    times = df[args.timestamp_column].to_numpy(dtype=float)
    signal = df[args.signal_column].to_numpy(dtype=float)
    # Normalize time to start at zero.
    times = times - times[0]
    signal = signal - np.mean(signal)

    fs, _ = wt.estimate_sampling_stats(times)
    bursts = detect_bursts(
        signal,
        times,
        fs,
        rms_window_s=args.rms_window,
        z_thresh=args.z_threshold,
        min_gap_s=args.min_gap,
        min_duration_s=args.min_duration,
    )
    if not bursts:
        print("No bursts detected; adjust thresholds or check the signal.")
        return

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    output_dir = None if args.no_plots else out_dir

    summaries: list[dict] = []
    for i, burst in enumerate(bursts, start=1):
        summary = analyze_burst(signal, times, burst, output_dir, i)
        if summary:
            summaries.append(summary)

    if summaries:
        summary_df = pd.DataFrame(summaries)
        csv_path = out_dir / "burst_summary.csv"
        summary_df.to_csv(csv_path, index=False)
        print(summary_df.to_string(index=False, float_format="%.3f"))
        print(f"\nWrote summary to {csv_path}")
    else:
        print("No summaries produced.")

    if output_dir is not None:
        overview_plot(df[args.timestamp_column].to_numpy(dtype=float), signal + np.mean(signal), bursts, output_dir)
        print(f"Plots saved in {output_dir}")


if __name__ == "__main__":
    main()
