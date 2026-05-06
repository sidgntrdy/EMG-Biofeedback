#!/usr/bin/env python3
"""
Burst detection plot with boxes around each burst (black and white for patent office).

Uses a simple envelope-threshold approach on Clean_EMG:
smooth the envelope, threshold at a fraction of the range, extract intervals.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from row_full_analysis import (
    Burst,
    clean_signal,
    estimate_sampling_stats,
)


def detect_bursts_envelope(
    cleaned: np.ndarray,
    times: np.ndarray,
    fs: float,
    rms_window_s: float = 0.3,
    threshold_frac: float = 0.35,
    min_gap_s: float = 0.5,
    min_duration_s: float = 0.5,
) -> List[Burst]:
    """Detect bursts from local RMS of the high-pass cleaned signal.

    During bursts the cleaned signal oscillates with large amplitude (high RMS);
    during rest it is flat (low RMS).  Polarity-independent.
    """
    win = max(1, int(round(fs * rms_window_s)))
    kernel = np.ones(win) / win
    rms = np.sqrt(np.convolve(cleaned ** 2, kernel, mode="same"))

    lo = float(np.percentile(rms, 10))
    hi = float(np.percentile(rms, 90))
    thresh = lo + threshold_frac * (hi - lo)
    active = rms > thresh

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

    merged: list[list[int]] = []
    for s, e in intervals:
        if not merged:
            merged.append([s, e])
            continue
        if times[s] - times[merged[-1][1]] < min_gap_s:
            merged[-1][1] = e
        else:
            merged.append([s, e])

    bursts: List[Burst] = []
    for s, e in merged:
        t0, t1 = float(times[s]), float(times[e])
        if t1 - t0 < min_duration_s:
            continue
        seg = rms[s:e + 1]
        peak_rel = int(np.argmax(seg))
        bursts.append(Burst(start=t0, end=t1, peak_time=float(times[s + peak_rel]), peak_rms=float(seg[peak_rel])))

    return bursts


def plot_burst_boxes_bw(
    times: np.ndarray,
    signal: np.ndarray,
    bursts: list[Burst],
    path: Path,
    title: str = "Detected bursts",
) -> None:
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(times, signal, color="black", linewidth=1.0, label="signal")

    t_lo, t_hi = float(times[0]), float(times[-1])
    time_pad = 0.15

    for b in bursts:
        t_min = max(t_lo, b.start - time_pad)
        t_max = min(t_hi, b.end + time_pad)
        mask = (times >= t_min) & (times <= t_max)
        if not np.any(mask):
            continue
        sig_segment = signal[mask]
        y_min, y_max = float(sig_segment.min()), float(sig_segment.max())
        y_margin = max(1.0, 0.04 * (y_max - y_min)) if y_max > y_min else 1.0
        rect = plt.Rectangle(
            (t_min, y_min - y_margin),
            t_max - t_min,
            (y_max - y_min) + 2 * y_margin,
            linewidth=1.5,
            edgecolor="black",
            facecolor="none",
        )
        ax.add_patch(rect)

    ax.set_xlabel("t", color="black")
    ax.set_ylabel("Amplitude (ADC counts)", color="black")
    ax.tick_params(colors="black")
    for spine in ax.spines.values():
        spine.set_color("black")
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")
    ax.grid(False)
    plt.tight_layout()
    plt.savefig(path, dpi=150, facecolor="white", edgecolor="none")
    plt.close()


def main() -> None:
    src = Path("march_2_data/emg_legexten_set2_84kg.csv")
    if not src.exists():
        raise FileNotFoundError(f"Input file not found: {src}")

    df = pd.read_csv(src)
    if "Timestamp" not in df.columns or "Clean_EMG" not in df.columns:
        raise KeyError("CSV must contain Timestamp and Clean_EMG columns")

    times = df["Timestamp"].to_numpy(dtype=float)
    fs, _ = estimate_sampling_stats(times)
    times = times - times[0]

    raw = df["Clean_EMG"].to_numpy(dtype=float)
    cleaned = clean_signal(raw, fs)

    print("Detecting bursts from cleaned signal RMS...")
    bursts = detect_bursts_envelope(
        cleaned, times, fs,
        rms_window_s=0.15,
        threshold_frac=0.35,
        min_gap_s=0.4,
        min_duration_s=0.5,
    )

    if not bursts:
        print("No bursts detected; adjust thresholds.")
        return

    print(f"Detected {len(bursts)} bursts")

    out_dir = Path("march_2_data")
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / "emg_legexten_set2_84kg_bursts_overview_boxes_bw.png"

    plot_burst_boxes_bw(times, cleaned, bursts, output_path)
    print(f"Saved black-and-white burst boxes plot to {output_path}")


if __name__ == "__main__":
    main()
