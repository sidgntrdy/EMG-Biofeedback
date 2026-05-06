#!/usr/bin/env python3
"""
All-in-one warblet + Ricker CWT analysis for EMG CSV.

Workflow:
1) Load CSV (Timestamp, Clean_EMG expected).
2) Detrend with rolling median and high-pass (20 Hz).
3) Detect bursts (RMS/MAD, merge gaps).
4) Full-signal plots: warblet scalogram + Ricker CWT.
5) Per-burst plots: warblet scalogram + Ricker CWT; summary CSV.

Usage:
    python3 row_full_analysis.py <input_csv> [--output-dir DIR]
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


activity_type = "leg_extension"

# burst detection for leg extension activity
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

# -------------------- Basic signal prep -------------------- #
def estimate_sampling_stats(times: np.ndarray) -> tuple[float, float]:
    if times.size < 2:
        return 1.0, 1.0
    diffs = np.diff(times)
    dt = float(np.median(diffs))
    fs = 1.0 / dt if dt > 0 else 1.0
    return fs, dt


def baseline_median(x: np.ndarray, fs: float, window_s: float = 0.5) -> np.ndarray:
    win = max(1, int(fs * window_s))
    return pd.Series(x).rolling(win, center=True, min_periods=1).median().to_numpy()


def high_pass_single_pole(x: np.ndarray, fs: float, cutoff: float) -> np.ndarray:
    rc = 1.0 / (2 * math.pi * cutoff)
    alpha = rc / (rc + 1.0 / fs)
    y = np.empty_like(x)
    y[0] = 0.0
    for i in range(1, x.size):
        y[i] = alpha * (y[i - 1] + x[i] - x[i - 1])
    return y


def clean_signal(raw: np.ndarray, fs: float) -> np.ndarray:
    base = baseline_median(raw, fs, window_s=0.5)
    detrended = raw - base
    return high_pass_single_pole(detrended, fs, cutoff=20.0)


# -------------------- Warblet transform -------------------- #
class WarbletGrid:
    def __init__(self, centers, freqs, sigmas, chirp_rates):
        self.centers = centers
        self.freqs = freqs
        self.sigmas = sigmas
        self.chirp_rates = chirp_rates


def make_default_grid(times: np.ndarray, fs: float) -> WarbletGrid:
    centers = np.linspace(times[0], times[-1], num=80)
    nyquist = 0.5 * fs
    freqs = np.linspace(0, min(250.0, nyquist), num=48)
    sigmas = np.linspace(0.5 * (1.0 / fs), max(0.05, (times[-1] - times[0]) / 8.0), num=16)
    chirp_rates = np.linspace(-200.0, 200.0, num=9)
    return WarbletGrid(centers=centers, freqs=freqs, sigmas=sigmas, chirp_rates=chirp_rates)


def warblet_atom(t: np.ndarray, t0: float, f0: float, sigma: float, c: float) -> np.ndarray:
    tau = t - t0
    envelope = np.exp(-0.5 * (tau / sigma) ** 2) / np.sqrt(sigma * np.sqrt(np.pi))
    phase = np.exp(1j * (2.0 * np.pi * f0 * tau + np.pi * c * tau ** 2))
    return envelope * phase


def warblet_transform(signal: np.ndarray, times: np.ndarray, grid: WarbletGrid, dt: float) -> np.ndarray:
    n_c, n_s, n_f, n_t = (grid.chirp_rates.size, grid.sigmas.size, grid.freqs.size, grid.centers.size)
    coeffs = np.empty((n_c, n_s, n_f, n_t), dtype=np.complex128)
    for ic, c in enumerate(grid.chirp_rates):
        for isg, sg in enumerate(grid.sigmas):
            for ifr, f0 in enumerate(grid.freqs):
                for it, t0 in enumerate(grid.centers):
                    atom = warblet_atom(times, t0, f0, sg, c)
                    coeffs[ic, isg, ifr, it] = np.sum(signal * np.conj(atom)) * dt
    return coeffs


def dominant_slice(coeffs: np.ndarray, grid: WarbletGrid) -> tuple[np.ndarray, np.ndarray]:
    magnitudes = np.abs(coeffs)
    best_chirp_idx = np.argmax(magnitudes, axis=0)
    best_coeff = np.take_along_axis(coeffs, best_chirp_idx[None, ...], axis=0)[0]
    best_chirp = grid.chirp_rates[best_chirp_idx]
    return best_coeff, best_chirp


# -------------------- Ricker CWT -------------------- #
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


# -------------------- Burst detection -------------------- #
class Burst:
    def __init__(self, start: float, end: float, peak_time: float, peak_rms: float):
        self.start = start
        self.end = end
        self.peak_time = peak_time
        self.peak_rms = peak_rms


def sliding_rms(signal: np.ndarray, window_samples: int) -> tuple[np.ndarray, np.ndarray]:
    window_samples = max(1, int(window_samples))
    if window_samples == 1:
        return np.abs(signal), np.arange(signal.size)
    kernel = np.ones(window_samples) / float(window_samples)
    power = np.convolve(signal ** 2, kernel, mode="valid")
    rms = np.sqrt(power)
    idx = np.arange(window_samples - 1, window_samples - 1 + rms.size)
    return rms, idx


def detect_bursts(signal: np.ndarray, times: np.ndarray, fs: float, rms_window_s: float = 0.08, z_thresh: float = 4.0, min_gap_s: float = 0.25, min_duration_s: float = 0.10) -> List[Burst]:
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
    intervals = []
    start = None
    for i, flag in enumerate(active):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            intervals.append((start, i - 1))
            start = None
    if start is not None:
        intervals.append((start, active.size - 1))
    # merge gaps
    merged = []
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


# -------------------- Plotters -------------------- #
def plot_warblet(times: np.ndarray, signal: np.ndarray, path: Path, title: str) -> None:
    fs, dt = estimate_sampling_stats(times)
    grid = make_default_grid(times, fs)
    coeffs = warblet_transform(signal, times, grid, dt)
    best_coeff, _ = dominant_slice(coeffs, grid)
    mag = np.abs(best_coeff).max(axis=0)
    plt.figure(figsize=(10, 4))
    extent = [grid.centers[0], grid.centers[-1], grid.freqs[0], grid.freqs[-1]]
    plt.imshow(mag, aspect="auto", origin="lower", extent=extent, cmap="magma")
    plt.colorbar(label="|warblet coeff|")
    plt.xlabel("Time center (s)")
    plt.ylabel("Frequency (Hz)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_cwt(times: np.ndarray, signal: np.ndarray, path: Path, title: str) -> None:
    dt = float(np.median(np.diff(times)))
    freqs = np.linspace(5.0, 100.0, num=48)
    widths = np.linspace(1, 30, num=freqs.size)
    coeffs = cwt_ricker(signal, widths)
    mag = np.abs(coeffs)
    extent = [times[0], times[-1], widths[-1], widths[0]]
    plt.figure(figsize=(10, 5))
    plt.imshow(mag, aspect="auto", origin="upper", extent=extent, cmap="jet")
    plt.colorbar(label="Magnitude")
    plt.xlabel("Time (s)")
    plt.ylabel("Scale (Lower=High Freq)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_overview(times: np.ndarray, signal: np.ndarray, bursts: List[Burst], path: Path) -> None:
    plt.figure(figsize=(10, 3))
    plt.plot(times, signal, color="k", linewidth=1.0, label="signal")
    for b in bursts:
        plt.axvspan(b.start, b.end, color="orange", alpha=0.25)
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude (ADC counts)")
    plt.title("Detected bursts")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


# -------------------- Main -------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description="Warblet + Ricker CWT analysis for EMG CSV (Timestamp, Clean_EMG).")
    parser.add_argument("input_csv", type=Path, help="Path to input CSV file")
    parser.add_argument(
        "--output-dir", "-o",
        type=Path,
        default=None,
        help="Output directory for plots and CSVs (default: <input_dir>/<input_stem>_output)",
    )
    args = parser.parse_args()
    src = args.input_csv.resolve()
    if not src.exists():
        raise SystemExit(f"Input file not found: {src}")

    if args.output_dir is not None:
        out_dir = Path(args.output_dir).resolve()
    else:
        out_dir = src.parent / f"{src.stem}_output"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(src)
    if "Timestamp" not in df.columns or "Clean_EMG" not in df.columns:
        raise KeyError(f"{src.name} must contain Timestamp and Clean_EMG columns")

    times = df["Timestamp"].to_numpy(dtype=float)
    fs, _ = estimate_sampling_stats(times)
    times = times - times[0]

    raw = df["Clean_EMG"].to_numpy(dtype=float)
    cleaned = clean_signal(raw, fs)

    df_out = df.copy()
    df_out["Timestamp"] = times
    df_out["Clean_HP"] = cleaned
    cleaned_path = out_dir / f"{src.stem}_hp.csv"
    df_out.to_csv(cleaned_path, index=False)
    print(f"Wrote cleaned data to {cleaned_path}")

    # Full-signal plots
    plot_warblet(times, cleaned - np.mean(cleaned), out_dir / "full_warblet.png", "Full-signal Warblet")
    plot_cwt(times, cleaned - np.mean(cleaned), out_dir / "full_cwt.png", "Full-signal CWT (Ricker)")

    # Burst detection
    if activity_type == "rowing":
        bursts = detect_bursts(cleaned - np.mean(cleaned), times, fs, rms_window_s=0.08, z_thresh=4.0, min_gap_s=0.25, min_duration_s=0.10)
    elif activity_type == "leg_extension":
        bursts = detect_bursts_envelope(
        cleaned, times, fs,
        rms_window_s=0.15,
        threshold_frac=0.35,
        min_gap_s=0.4,
        min_duration_s=0.5,
    )
    else:
        raise ValueError(f"Invalid activity type: {activity_type}")
    if not bursts:
        print("No bursts detected; adjust thresholds.")
        return
    plot_overview(times, cleaned, bursts, out_dir / "bursts_overview.png")

    summaries = []
    widths = np.arange(1, 31)
    for i, b in enumerate(bursts, start=1):
        mask = (times >= b.start) & (times <= b.end)
        sig_b = cleaned[mask] - np.mean(cleaned[mask])
        t_b = times[mask]
        if sig_b.size == 0:
            continue
        # Warblet burst plot
        plot_warblet(t_b - t_b[0], sig_b, out_dir / f"burst_{i:02d}_warblet.png", f"Burst {i:02d} Warblet")
        # CWT burst plot
        coeffs = cwt_ricker(sig_b, widths)
        mag = np.abs(coeffs)
        extent = [0, t_b[-1] - t_b[0], widths[-1], widths[0]]
        plt.figure(figsize=(10, 5))
        plt.imshow(mag, aspect="auto", origin="upper", extent=extent, cmap="jet")
        plt.colorbar(label="Magnitude")
        plt.xlabel("Time (s)")
        plt.ylabel("Scale (Lower=High Freq)")
        plt.title(f"Burst {i:02d} CWT (Ricker)")
        plt.tight_layout()
        plt.savefig(out_dir / f"burst_{i:02d}_cwt.png", dpi=150)
        plt.close()

        # Simple ridge proxy: median freq from warblet ridge collapse
        fs_b, dt_b = estimate_sampling_stats(t_b - t_b[0])
        grid_b = make_default_grid(t_b - t_b[0], fs_b)
        coeffs_b = warblet_transform(sig_b, t_b - t_b[0], grid_b, dt_b)
        best_b, _ = dominant_slice(coeffs_b, grid_b)
        mag_b = np.abs(best_b)
        max_idx = np.unravel_index(np.argmax(mag_b), mag_b.shape)
        freq_peak = grid_b.freqs[max_idx[1]]

        summaries.append(
            {
                "burst_index": i,
                "onset_s": b.start,
                "offset_s": b.end,
                "duration_s": b.end - b.start,
                "peak_rms": b.peak_rms,
                "warblet_peak_freq_hz": float(freq_peak),
            }
        )

    if summaries:
        summary_path = out_dir / "burst_summary.csv"
        pd.DataFrame(summaries).to_csv(summary_path, index=False)
        print(pd.DataFrame(summaries).to_string(index=False, float_format="%.3f"))
        print(f"Wrote summary to {summary_path}")
    print(f"Plots saved in {out_dir}")


if __name__ == "__main__":
    main()
