#!/usr/bin/env python3
"""
Quick 3-channel burst overview plot.

Loads a 3-channel CSV, cleans each channel, detects bursts on MAIN,
and produces a single subplot figure with one row per channel.

Usage:
    python3 plot_3channel_bursts_overview.py <input_csv> [--output-dir DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from row_full_analysis import (
    Burst,
    clean_signal,
    detect_bursts_envelope,
    estimate_sampling_stats,
)

CHANNELS = [
    ("MAIN", "Raw_Signal_MAIN"),
    ("A", "Raw_Signal_A"),
    ("B", "Raw_Signal_B"),
]


def burst_peaks(
    times: np.ndarray,
    signals: list[np.ndarray],
    bursts: list[Burst],
    channel_names: list[str],
) -> list[dict]:
    """Return per-burst peak amplitude and time for every channel."""
    rows: list[dict] = []
    for i, b in enumerate(bursts, start=1):
        mask = (times >= b.start) & (times <= b.end)
        row: dict = {
            "burst": i,
            "onset_s": b.start,
            "offset_s": b.end,
            "duration_s": b.end - b.start,
        }
        for name, sig in zip(channel_names, signals):
            seg = sig[mask]
            t_seg = times[mask]
            pos_idx = int(np.argmax(seg))
            neg_idx = int(np.argmin(seg))
            pos_val = float(seg[pos_idx])
            neg_val = float(seg[neg_idx])
            row[f"pos_peak_{name}"] = pos_val
            row[f"pos_peak_time_{name}"] = float(t_seg[pos_idx])
            row[f"neg_peak_{name}"] = neg_val
            row[f"neg_peak_time_{name}"] = float(t_seg[neg_idx])
            row[f"peak_to_peak_{name}"] = pos_val - neg_val
            row[f"mean_{name}"] = float(np.mean(seg))
            row[f"max_{name}"] = pos_val
            row[f"min_{name}"] = neg_val
        rows.append(row)
    return rows


def plot_overview_3ch(
    times: np.ndarray,
    signals: list[np.ndarray],
    bursts: list[Burst],
    channel_names: list[str],
    peaks: list[dict],
    path: Path,
    title: str,
) -> None:
    fig, axes = plt.subplots(len(signals), 1, figsize=(14, 3 * len(signals)), sharex=True)
    if len(signals) == 1:
        axes = [axes]
    for ax, sig, name in zip(axes, signals, channel_names):
        ax.plot(times, sig, color="k", linewidth=0.6)
        for b in bursts:
            ax.axvspan(b.start, b.end, color="orange", alpha=0.25)
        for row in peaks:
            pt_pos = row[f"pos_peak_time_{name}"]
            pv_pos = row[f"pos_peak_{name}"]
            ax.plot(pt_pos, pv_pos, "rv", markersize=5)
            ax.annotate(
                f"+{pv_pos:.0f}",
                xy=(pt_pos, pv_pos),
                xytext=(0, 6), textcoords="offset points",
                fontsize=6, color="red", ha="center",
            )
            pt_neg = row[f"neg_peak_time_{name}"]
            pv_neg = row[f"neg_peak_{name}"]
            ax.plot(pt_neg, pv_neg, "b^", markersize=5)
            ax.annotate(
                f"{pv_neg:.0f}",
                xy=(pt_neg, pv_neg),
                xytext=(0, -10), textcoords="offset points",
                fontsize=6, color="blue", ha="center",
            )
        ax.set_ylabel(f"{name}\nAmplitude (ADC counts)")
        ax.set_title(f"Channel {name}")

    main_ylim = axes[0].get_ylim()
    for ax in axes[1:]:
        ax.set_ylim(main_ylim)

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(title, fontsize=14, y=1.01)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="3-channel burst overview plot.")
    parser.add_argument("input_csv", type=Path, help="Path to 3-channel CSV")
    parser.add_argument(
        "--output-dir", "-o", type=Path, default=None,
        help="Output directory (default: <input_dir>/<stem>_3ch_output)",
    )
    parser.add_argument("--rms-window-s", type=float, default=0.20, help="Burst RMS window in seconds (default: 0.20)")
    parser.add_argument("--threshold-frac", type=float, default=0.45, help="Burst threshold fraction (default: 0.45, less sensitive)")
    parser.add_argument("--min-gap-s", type=float, default=0.5, help="Min gap to merge bursts in seconds (default: 0.5)")
    parser.add_argument("--min-duration-s", type=float, default=0.7, help="Min burst duration in seconds (default: 0.7, less sensitive)")
    args = parser.parse_args()

    src = args.input_csv.resolve()
    if not src.exists():
        raise SystemExit(f"Input file not found: {src}")

    out_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else src.parent / f"{src.stem}_3ch_output"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(src)
    for _, col in CHANNELS:
        if col not in df.columns:
            raise KeyError(f"Expected column {col!r} not found in {src.name}")

    times = df["Timestamp"].to_numpy(dtype=float)
    fs, _ = estimate_sampling_stats(times)
    times = times - times[0]

    channel_names: list[str] = []
    cleaned_signals: list[np.ndarray] = []
    for name, col in CHANNELS:
        raw = df[col].to_numpy(dtype=float)
        cleaned = clean_signal(raw, fs)
        channel_names.append(name)
        cleaned_signals.append(cleaned)

    bursts = detect_bursts_envelope(
        cleaned_signals[0], times, fs,
        rms_window_s=args.rms_window_s,
        threshold_frac=args.threshold_frac,
        min_gap_s=args.min_gap_s,
        min_duration_s=args.min_duration_s,
    )
    print(f"{len(bursts)} bursts detected on MAIN channel")
    if not bursts:
        print("No bursts detected with current settings.")
        return

    peaks = burst_peaks(times, cleaned_signals, bursts, channel_names)

    peaks_df = pd.DataFrame(peaks)
    csv_path = out_dir / "burst_peaks.csv"
    peaks_df.to_csv(csv_path, index=False)
    print(f"Wrote burst peaks → {csv_path}")

    for name in channel_names:
        ptp = peaks_df[f"peak_to_peak_{name}"]
        print(f"\n  Channel {name}:")
        print(f"    pos peak   → min={peaks_df[f'pos_peak_{name}'].min():.1f}  "
              f"max={peaks_df[f'pos_peak_{name}'].max():.1f}  "
              f"avg={peaks_df[f'pos_peak_{name}'].mean():.1f}")
        print(f"    neg peak   → min={peaks_df[f'neg_peak_{name}'].min():.1f}  "
              f"max={peaks_df[f'neg_peak_{name}'].max():.1f}  "
              f"avg={peaks_df[f'neg_peak_{name}'].mean():.1f}")
        print(f"    mean       → min={peaks_df[f'mean_{name}'].min():.1f}  "
              f"max={peaks_df[f'mean_{name}'].max():.1f}  "
              f"avg={peaks_df[f'mean_{name}'].mean():.1f}")
        print(f"    peak-to-peak → min={ptp.min():.1f}  "
              f"max={ptp.max():.1f}  avg={ptp.mean():.1f}")

    out_path = out_dir / "bursts_overview.png"
    plot_overview_3ch(
        times, cleaned_signals, bursts, channel_names, peaks, out_path,
        f"Detected Bursts – {src.stem}",
    )
    print(f"Saved → {out_path}")


if __name__ == "__main__":
    main()
