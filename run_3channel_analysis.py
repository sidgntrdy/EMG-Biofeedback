#!/usr/bin/env python3
"""
3-Channel EMG warblet + Ricker-CWT analysis.

Runs the same pipeline as row_full_analysis.py on each channel of a
3-channel CSV (Raw_Signal_MAIN, Raw_Signal_A, Raw_Signal_B), producing
subplot figures with one row per channel.

Burst windows are detected on the MAIN channel and applied to all three
channels so per-burst plots stay aligned.

Usage:
    python3 run_3channel_analysis.py <input_csv> [--output-dir DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from row_full_analysis import (
    Burst,
    WarbletGrid,
    clean_signal,
    cwt_ricker,
    detect_bursts_envelope,
    dominant_slice,
    estimate_sampling_stats,
    make_default_grid,
    warblet_transform,
)

CHANNELS = [
    ("MAIN", "Raw_Signal_MAIN"),
    ("A", "Raw_Signal_A"),
    ("B", "Raw_Signal_B"),
]


# -------------------- subplot plotters -------------------- #

def plot_overview_3ch(
    times: np.ndarray,
    signals: list[np.ndarray],
    bursts_per_ch: list[list[Burst]],
    channel_names: list[str],
    path: Path,
) -> None:
    fig, axes = plt.subplots(len(signals), 1, figsize=(12, 3 * len(signals)), sharex=True)
    if len(signals) == 1:
        axes = [axes]
    for ax, sig, bursts, name in zip(axes, signals, bursts_per_ch, channel_names):
        ax.plot(times, sig, color="k", linewidth=0.6)
        for b in bursts:
            ax.axvspan(b.start, b.end, color="orange", alpha=0.25)
        ax.set_ylabel(f"{name}\nAmplitude (ADC counts)")
        ax.set_title(f"Channel {name}")

    main_ylim = axes[0].get_ylim()
    for ax in axes[1:]:
        ax.set_ylim(main_ylim)

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Detected Bursts – 3 Channels", fontsize=14, y=1.01)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_cwt_3ch(
    times: np.ndarray,
    signals: list[np.ndarray],
    channel_names: list[str],
    path: Path,
    title: str,
) -> None:
    widths = np.linspace(1, 30, num=48)

    fig, axes = plt.subplots(len(signals), 1, figsize=(12, 5 * len(signals)), sharex=True)
    if len(signals) == 1:
        axes = [axes]
    extent = [times[0], times[-1], widths[-1], widths[0]]

    for ax, sig, name in zip(axes, signals, channel_names):
        coeffs = cwt_ricker(sig, widths)
        mag = np.abs(coeffs)
        im = ax.imshow(mag, aspect="auto", origin="upper", extent=extent, cmap="jet")
        fig.colorbar(im, ax=ax, label="Magnitude")
        ax.set_ylabel(f"{name}\nScale")
        ax.set_title(f"Channel {name}")

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(title, fontsize=14, y=1.01)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_burst_warblet_3ch(
    burst_times: list[np.ndarray],
    burst_signals: list[np.ndarray],
    channel_names: list[str],
    path: Path,
    title: str,
) -> None:
    """Warblet scalogram subplots for a single burst window across channels."""
    fig, axes = plt.subplots(len(burst_signals), 1, figsize=(12, 4 * len(burst_signals)), sharex=True)
    if len(burst_signals) == 1:
        axes = [axes]

    for ax, t_b, sig_b, name in zip(axes, burst_times, burst_signals, channel_names):
        if sig_b.size < 4:
            ax.text(0.5, 0.5, "too few samples", transform=ax.transAxes, ha="center")
            ax.set_title(f"Channel {name}")
            continue
        fs_b, dt_b = estimate_sampling_stats(t_b)
        grid = make_default_grid(t_b, fs_b)
        coeffs = warblet_transform(sig_b, t_b, grid, dt_b)
        best_coeff, _ = dominant_slice(coeffs, grid)
        mag = np.abs(best_coeff).max(axis=0)
        extent = [grid.centers[0], grid.centers[-1], grid.freqs[0], grid.freqs[-1]]
        im = ax.imshow(mag, aspect="auto", origin="lower", extent=extent, cmap="magma")
        fig.colorbar(im, ax=ax, label="|warblet coeff|")
        ax.set_ylabel(f"{name}\nFreq (Hz)")
        ax.set_title(f"Channel {name}")

    axes[-1].set_xlabel("Time center (s)")
    fig.suptitle(title, fontsize=14, y=1.01)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_burst_cwt_3ch(
    burst_times: list[np.ndarray],
    burst_signals: list[np.ndarray],
    channel_names: list[str],
    path: Path,
    title: str,
) -> None:
    """Ricker-CWT subplots for a single burst window across channels."""
    widths = np.arange(1, 31)

    fig, axes = plt.subplots(len(burst_signals), 1, figsize=(12, 5 * len(burst_signals)), sharex=True)
    if len(burst_signals) == 1:
        axes = [axes]

    for ax, t_b, sig_b, name in zip(axes, burst_times, burst_signals, channel_names):
        if sig_b.size < 4:
            ax.text(0.5, 0.5, "too few samples", transform=ax.transAxes, ha="center")
            ax.set_title(f"Channel {name}")
            continue
        coeffs = cwt_ricker(sig_b, widths)
        mag = np.abs(coeffs)
        extent = [0, t_b[-1] - t_b[0], widths[-1], widths[0]]
        im = ax.imshow(mag, aspect="auto", origin="upper", extent=extent, cmap="jet")
        fig.colorbar(im, ax=ax, label="Magnitude")
        ax.set_ylabel(f"{name}\nScale")
        ax.set_title(f"Channel {name}")

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(title, fontsize=14, y=1.01)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# -------------------- main -------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(
        description="3-channel EMG warblet + Ricker-CWT analysis.",
    )
    parser.add_argument("input_csv", type=Path, help="Path to 3-channel CSV")
    parser.add_argument(
        "--output-dir", "-o", type=Path, default=None,
        help="Output directory (default: <input_dir>/<stem>_3ch_output)",
    )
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

    # Clean each channel
    channel_names: list[str] = []
    cleaned_signals: list[np.ndarray] = []
    for name, col in CHANNELS:
        raw = df[col].to_numpy(dtype=float)
        cleaned = clean_signal(raw, fs)
        channel_names.append(name)
        cleaned_signals.append(cleaned)

    # Save cleaned data
    df_out = pd.DataFrame({"Timestamp": times})
    for name, sig in zip(channel_names, cleaned_signals):
        df_out[f"Clean_HP_{name}"] = sig
    cleaned_path = out_dir / f"{src.stem}_hp.csv"
    df_out.to_csv(cleaned_path, index=False)
    print(f"Wrote cleaned data → {cleaned_path}")

    # Zero-mean versions for spectral analysis
    zm_signals = [s - np.mean(s) for s in cleaned_signals]

    # ---- Full-signal CWT ----
    print("Computing full-signal CWT (3 channels)…")
    plot_cwt_3ch(times, zm_signals, channel_names,
                 out_dir / "full_cwt.png", "Full-Signal CWT (Ricker) – 3 Channels")

    # ---- Burst detection on MAIN channel only, applied to all channels ----
    main_bursts = detect_bursts_envelope(
        cleaned_signals[0], times, fs,
        rms_window_s=0.15,
        threshold_frac=0.35,
        min_gap_s=0.4,
        min_duration_s=0.5,
    )
    print(f"  {len(main_bursts)} bursts detected on MAIN channel")

    plot_overview_3ch(times, cleaned_signals,
                      [main_bursts] * len(channel_names), channel_names,
                      out_dir / "bursts_overview.png")
    if not main_bursts:
        print("No bursts detected on MAIN channel; skipping per-burst plots.")
        print(f"Plots saved in {out_dir}")
        return

    summaries: list[dict] = []
    for i, b in enumerate(main_bursts, start=1):
        mask = (times >= b.start) & (times <= b.end)
        t_window = times[mask]

        burst_times_ch: list[np.ndarray] = []
        burst_sigs_ch: list[np.ndarray] = []
        for sig in cleaned_signals:
            seg = sig[mask] - np.mean(sig[mask])
            burst_times_ch.append(t_window - t_window[0])
            burst_sigs_ch.append(seg)

        if t_window.size < 4:
            continue

        print(f"  Burst {i:02d}  ({b.start:.2f}–{b.end:.2f} s) …")

        plot_burst_warblet_3ch(
            burst_times_ch, burst_sigs_ch, channel_names,
            out_dir / f"burst_{i:02d}_warblet.png",
            f"Burst {i:02d} Warblet – 3 Channels",
        )
        plot_burst_cwt_3ch(
            burst_times_ch, burst_sigs_ch, channel_names,
            out_dir / f"burst_{i:02d}_cwt.png",
            f"Burst {i:02d} CWT (Ricker) – 3 Channels",
        )

        # Summary: peak warblet freq per channel
        row: dict = {
            "burst_index": i,
            "onset_s": b.start,
            "offset_s": b.end,
            "duration_s": b.end - b.start,
        }
        for name, t_b, sig_b in zip(channel_names, burst_times_ch, burst_sigs_ch):
            if sig_b.size < 4:
                row[f"peak_freq_hz_{name}"] = float("nan")
                continue
            fs_b, dt_b = estimate_sampling_stats(t_b)
            grid_b = make_default_grid(t_b, fs_b)
            coeffs_b = warblet_transform(sig_b, t_b, grid_b, dt_b)
            best_b, _ = dominant_slice(coeffs_b, grid_b)
            mag_b = np.abs(best_b)
            max_idx = np.unravel_index(np.argmax(mag_b), mag_b.shape)
            row[f"peak_freq_hz_{name}"] = float(grid_b.freqs[max_idx[1]])
        summaries.append(row)

    if summaries:
        summary_df = pd.DataFrame(summaries)
        summary_path = out_dir / "burst_summary.csv"
        summary_df.to_csv(summary_path, index=False)
        print(summary_df.to_string(index=False, float_format="%.3f"))
        print(f"Wrote summary → {summary_path}")

    print(f"All plots saved in {out_dir}")


if __name__ == "__main__":
    main()
