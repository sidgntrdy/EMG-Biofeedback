#!/usr/bin/env python3
"""
Calculate noise-floor metrics between detected bursts.

For each inter-burst segment (end of burst i -> start of burst i+1), this script
computes common noise metrics and writes them to CSV.

Default burst detection uses rowing settings.

Usage:
    python calc_noise_floor_between_bursts.py <input_csv> [--signal-col Clean_EMG]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from row_full_analysis import clean_signal, detect_bursts, detect_bursts_envelope, estimate_sampling_stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if x.size else float("nan")


def dominant_frequency_hz(seg: np.ndarray, fs: float, min_hz: float = 1.0) -> float:
    """Estimate dominant frequency from one-sided FFT magnitude."""
    if seg.size < 8 or fs <= 0:
        return float("nan")
    x = seg - np.mean(seg)
    win = np.hanning(x.size)
    spec = np.abs(np.fft.rfft(x * win))
    freqs = np.fft.rfftfreq(x.size, d=1.0 / fs)
    valid = freqs >= min_hz
    if not np.any(valid):
        return float("nan")
    idx = int(np.argmax(spec[valid]))
    return float(freqs[valid][idx])


def segment_stats(seg: np.ndarray, fs: float) -> dict:
    return {
        "samples": int(seg.size),
        "mean": float(np.mean(seg)),
        "std": float(np.std(seg)),
        "rms": rms(seg),
        "median_abs": float(np.median(np.abs(seg))),
        "p95_abs": float(np.percentile(np.abs(seg), 95)),
        "max": float(np.max(seg)),
        "min": float(np.min(seg)),
        "peak_to_peak": float(np.max(seg) - np.min(seg)),
        "dominant_freq_hz": dominant_frequency_hz(seg, fs),
    }


def weighted_dominant_frequency_hz(df: pd.DataFrame) -> float:
    """Weighted average of per-segment dominant frequency by segment duration."""
    if df.empty:
        return float("nan")
    valid = df["dominant_freq_hz"].notna() & df["duration_s"].notna() & (df["duration_s"] > 0)
    if not np.any(valid):
        return float("nan")
    freqs = df.loc[valid, "dominant_freq_hz"].to_numpy(dtype=float)
    weights = df.loc[valid, "duration_s"].to_numpy(dtype=float)
    return float(np.average(freqs, weights=weights))


def save_noise_spectrum_plot(noise_seg: np.ndarray, fs: float, out_path: Path) -> bool:
    """Save a compact FFT magnitude plot for the noise-only samples."""
    if noise_seg.size < 16 or fs <= 0:
        return False
    x = noise_seg - np.mean(noise_seg)
    win = np.hanning(x.size)
    spec = np.abs(np.fft.rfft(x * win))
    freqs = np.fft.rfftfreq(x.size, d=1.0 / fs)
    valid = freqs >= 0.5
    if not np.any(valid):
        return False

    plt.figure(figsize=(8, 3))
    plt.plot(freqs[valid], spec[valid], color="tab:purple", linewidth=1.0)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude")
    plt.title("Noise Spectrum (between bursts)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return True


def compute_snr_db(signal_seg: np.ndarray, noise_seg: np.ndarray) -> dict:
    """Compute RMS/power SNR in dB from signal and noise segments."""
    signal_rms = rms(signal_seg)
    noise_rms = rms(noise_seg)
    eps = 1e-12
    snr_db = 20.0 * np.log10((signal_rms + eps) / (noise_rms + eps))
    return {
        "signal_samples": int(signal_seg.size),
        "noise_samples": int(noise_seg.size),
        "signal_rms": float(signal_rms),
        "noise_rms": float(noise_rms),
        "snr_db": float(snr_db),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Calculate noise floor between bursts.")
    parser.add_argument("input_csv", type=Path, help="Input CSV path")
    parser.add_argument("--signal-col", default="Clean_EMG", help="Signal column (default: Clean_EMG)")
    parser.add_argument(
        "--activity-type",
        choices=["rowing", "leg_extension"],
        default="rowing",
        help="Activity type for burst detection (default: rowing)",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=Path,
        default=None,
        help="Output directory (default: <input_dir>/<input_stem>_output)",
    )
    parser.add_argument("--rms-window-s", type=float, default=0.10, help="Burst RMS window seconds")
    parser.add_argument("--z-thresh", type=float, default=4.8, help="Burst detection z-threshold")
    parser.add_argument("--min-gap-s", type=float, default=0.30, help="Gap merge threshold in seconds")
    parser.add_argument("--min-duration-s", type=float, default=0.20, help="Minimum burst duration in seconds")
    args = parser.parse_args()

    src = args.input_csv.resolve()
    if not src.exists():
        raise SystemExit(f"Input file not found: {src}")

    out_dir = Path(args.output_dir).resolve() if args.output_dir else src.parent / f"{src.stem}_output"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(src)
    if "Timestamp" not in df.columns:
        raise KeyError(f"{src.name} must contain Timestamp")
    if args.signal_col not in df.columns:
        raise KeyError(f"{src.name} must contain {args.signal_col!r}")

    times = df["Timestamp"].to_numpy(dtype=float)
    fs, _ = estimate_sampling_stats(times)
    times = times - times[0]

    raw = df[args.signal_col].to_numpy(dtype=float)
    cleaned = clean_signal(raw, fs)
    centered = cleaned - np.mean(cleaned)

    if args.activity_type == "rowing":
        bursts = detect_bursts(
            centered,
            times,
            fs,
            rms_window_s=args.rms_window_s,
            z_thresh=args.z_thresh,
            min_gap_s=args.min_gap_s,
            min_duration_s=args.min_duration_s,
        )
    else:
        bursts = detect_bursts_envelope(
            cleaned,
            times,
            fs,
            rms_window_s=0.15,
            threshold_frac=0.35,
            min_gap_s=0.4,
            min_duration_s=0.5,
        )
    print(f"Detected {len(bursts)} bursts")

    # Build masks for burst-active (signal) and between-burst (noise) samples.
    burst_mask = np.zeros(times.shape, dtype=bool)
    for b in bursts:
        burst_mask |= (times >= b.start) & (times <= b.end)

    between_mask = np.zeros(times.shape, dtype=bool)
    for i in range(max(0, len(bursts) - 1)):
        b0 = bursts[i]
        b1 = bursts[i + 1]
        between_mask |= (times > b0.end) & (times < b1.start)

    # If there are no true "between bursts" samples (e.g., <2 bursts), use all non-burst samples.
    if not np.any(between_mask):
        between_mask = ~burst_mask
        print("No between-burst region found; using all non-burst samples for noise.")

    signal_seg = centered[burst_mask]
    noise_seg = centered[between_mask]
    if signal_seg.size > 0 and noise_seg.size > 0:
        snr = compute_snr_db(signal_seg, noise_seg)
    else:
        snr = None

    rows: list[dict] = []
    for i in range(len(bursts) - 1):
        b0 = bursts[i]
        b1 = bursts[i + 1]
        mask = (times > b0.end) & (times < b1.start)
        seg = cleaned[mask]
        t_seg = times[mask]
        if seg.size < 2:
            continue

        row = {
            "segment_index": i + 1,
            "between_burst_i": i + 1,
            "between_burst_j": i + 2,
            "start_s": float(t_seg[0]),
            "end_s": float(t_seg[-1]),
            "duration_s": float(t_seg[-1] - t_seg[0]),
        }
        row.update(segment_stats(seg, fs))
        rows.append(row)

    if not rows:
        print("No valid inter-burst segments found for per-segment CSV.")

    if rows:
        out_csv = out_dir / "noise_floor_between_bursts.csv"
        out_df = pd.DataFrame(rows)
        out_df.to_csv(out_csv, index=False)
        print(f"Wrote noise-floor CSV -> {out_csv}")
        weighted_dom_freq = weighted_dominant_frequency_hz(out_df)

        print(
            "Noise floor summary:",
            f"RMS mean={out_df['rms'].mean():.2f}",
            f"RMS max={out_df['rms'].max():.2f}",
            f"P95|x| mean={out_df['p95_abs'].mean():.2f}",
            f"Dominant freq median={out_df['dominant_freq_hz'].median():.2f} Hz",
            f"Dominant freq weighted={weighted_dom_freq:.2f} Hz",
        )

        noise_summary_csv = out_dir / "noise_summary.csv"
        pd.DataFrame(
            [
                {
                    "dominant_freq_median_hz": float(out_df["dominant_freq_hz"].median()),
                    "dominant_freq_weighted_hz": weighted_dom_freq,
                    "noise_rms_mean": float(out_df["rms"].mean()),
                    "noise_rms_max": float(out_df["rms"].max()),
                    "noise_p95_abs_mean": float(out_df["p95_abs"].mean()),
                }
            ]
        ).to_csv(noise_summary_csv, index=False)
        print(f"Wrote noise summary CSV -> {noise_summary_csv}")

    spectrum_path = out_dir / "noise_spectrum.png"
    if save_noise_spectrum_plot(noise_seg, fs, spectrum_path):
        print(f"Wrote noise spectrum plot -> {spectrum_path}")
    else:
        print("Could not create noise spectrum plot (insufficient noise samples).")

    if snr is not None:
        snr_csv = out_dir / "snr_summary.csv"
        pd.DataFrame([snr]).to_csv(snr_csv, index=False)
        print(
            "SNR summary:",
            f"SNR={snr['snr_db']:.2f} dB",
            f"signal_rms={snr['signal_rms']:.2f}",
            f"noise_rms={snr['noise_rms']:.2f}",
        )
        print(f"Wrote SNR CSV -> {snr_csv}")
    else:
        print("Could not compute SNR (missing signal or noise samples).")


if __name__ == "__main__":
    main()
