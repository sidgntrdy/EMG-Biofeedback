#!/usr/bin/env python3
"""
Plot burst data for single-channel rowing EMG CSVs.

Expected columns:
- Timestamp
- Clean_EMG (default) or a user-selected signal column

Outputs:
- bursts_overview.png (signal + burst windows + pos/neg peak labels)
- burst_data.csv (per-burst stats)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from row_full_analysis import clean_signal, detect_bursts, estimate_sampling_stats


def compute_burst_rows(times: np.ndarray, signal: np.ndarray, bursts: list) -> list[dict]:
    rows: list[dict] = []
    for i, b in enumerate(bursts, start=1):
        mask = (times >= b.start) & (times <= b.end)
        seg = signal[mask]
        t_seg = times[mask]
        if seg.size == 0:
            continue
        pos_idx = int(np.argmax(seg))
        neg_idx = int(np.argmin(seg))
        pos_peak = float(seg[pos_idx])
        neg_peak = float(seg[neg_idx])
        rows.append(
            {
                "burst_index": i,
                "onset_s": float(b.start),
                "offset_s": float(b.end),
                "duration_s": float(b.end - b.start),
                "peak_rms": float(b.peak_rms),
                "pos_peak": pos_peak,
                "pos_peak_time_s": float(t_seg[pos_idx]),
                "neg_peak": neg_peak,
                "neg_peak_time_s": float(t_seg[neg_idx]),
                "peak_to_peak": pos_peak - neg_peak,
                "mean": float(np.mean(seg)),
                "max": float(np.max(seg)),
                "min": float(np.min(seg)),
            }
        )
    return rows


def plot_overview(times: np.ndarray, signal: np.ndarray, bursts: list, rows: list[dict], out_path: Path) -> None:
    plt.figure(figsize=(12, 4))
    plt.plot(times, signal, color="k", linewidth=0.8, label="Clean HP signal")

    for i, b in enumerate(bursts, start=1):
        plt.axvspan(b.start, b.end, color="orange", alpha=0.22)
        plt.text((b.start + b.end) / 2.0, plt.ylim()[1] * 0.9, f"B{i}", ha="center", va="center", fontsize=7)

    for row in rows:
        plt.plot(row["pos_peak_time_s"], row["pos_peak"], "rv", markersize=5)
        plt.annotate(
            f"+{row['pos_peak']:.0f}",
            xy=(row["pos_peak_time_s"], row["pos_peak"]),
            xytext=(0, 7),
            textcoords="offset points",
            fontsize=7,
            color="red",
            ha="center",
        )
        plt.plot(row["neg_peak_time_s"], row["neg_peak"], "b^", markersize=5)
        plt.annotate(
            f"{row['neg_peak']:.0f}",
            xy=(row["neg_peak_time_s"], row["neg_peak"]),
            xytext=(0, -10),
            textcoords="offset points",
            fontsize=7,
            color="blue",
            ha="center",
        )

    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude (ADC counts)")
    plt.title("Rowing Burst Overview")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot burst data for single-channel rowing EMG CSV.")
    parser.add_argument("input_csv", type=Path, help="Path to rowing CSV")
    parser.add_argument("--signal-col", default="Clean_EMG", help="Signal column name (default: Clean_EMG)")
    parser.add_argument("--rms-window-s", type=float, default=0.10, help="RMS window seconds for burst detection (default: 0.10)")
    parser.add_argument("--z-thresh", type=float, default=4.8, help="Z-score threshold for burst detection (default: 4.8)")
    parser.add_argument("--min-gap-s", type=float, default=0.30, help="Minimum gap to merge bursts in seconds (default: 0.30)")
    parser.add_argument("--min-duration-s", type=float, default=0.20, help="Minimum burst duration in seconds (default: 0.20)")
    parser.add_argument(
        "--min-peak-to-peak",
        type=float,
        default=900.0,
        help="Post-filter: drop bursts with peak-to-peak below this value (default: 900)",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=Path,
        default=None,
        help="Output directory (default: <input_dir>/<input_stem>_output)",
    )
    args = parser.parse_args()

    src = args.input_csv.resolve()
    if not src.exists():
        raise SystemExit(f"Input file not found: {src}")

    out_dir = Path(args.output_dir).resolve() if args.output_dir else src.parent / f"{src.stem}_output"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(src)
    if "Timestamp" not in df.columns:
        raise KeyError(f"{src.name} must contain a Timestamp column")
    if args.signal_col not in df.columns:
        raise KeyError(f"{src.name} must contain signal column {args.signal_col!r}")

    times = df["Timestamp"].to_numpy(dtype=float)
    fs, _ = estimate_sampling_stats(times)
    times = times - times[0]

    raw = df[args.signal_col].to_numpy(dtype=float)
    cleaned = clean_signal(raw, fs)
    centered = cleaned - np.mean(cleaned)

    bursts = detect_bursts(
        centered,
        times,
        fs,
        rms_window_s=args.rms_window_s,
        z_thresh=args.z_thresh,
        min_gap_s=args.min_gap_s,
        min_duration_s=args.min_duration_s,
    )
    print(f"Detected {len(bursts)} raw bursts")
    if not bursts:
        print("No bursts detected; try lowering z_thresh.")
        return

    rows = compute_burst_rows(times, cleaned, bursts)
    # Filter out low-amplitude spur bursts.
    rows = [r for r in rows if r["peak_to_peak"] >= args.min_peak_to_peak]
    print(f"Kept {len(rows)} bursts after peak-to-peak filter >= {args.min_peak_to_peak:.1f}")
    if not rows:
        print("No bursts left after filtering; lower --min-peak-to-peak.")
        return

    kept_ids = {int(r["burst_index"]) for r in rows}
    bursts = [b for i, b in enumerate(bursts, start=1) if i in kept_ids]
    for new_i, (row, b) in enumerate(zip(rows, bursts), start=1):
        row["burst_index"] = new_i
        b.start = float(row["onset_s"])
        b.end = float(row["offset_s"])

    csv_path = out_dir / "burst_data.csv"
    stats_df = pd.DataFrame(rows)
    stats_df.to_csv(csv_path, index=False)
    print(f"Wrote burst stats -> {csv_path}")

    overview_path = out_dir / "bursts_overview.png"
    plot_overview(times, cleaned, bursts, rows, overview_path)
    print(f"Saved overview plot -> {overview_path}")

    print(
        "Peak-to-peak max:",
        f"{stats_df['peak_to_peak'].max():.2f}",
        "Peak-to-peak mean:",
        f"{stats_df['peak_to_peak'].mean():.2f}",
    )


if __name__ == "__main__":
    main()
