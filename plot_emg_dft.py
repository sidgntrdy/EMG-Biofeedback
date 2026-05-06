#!/usr/bin/env python3
"""
Detect active EMG windows (bursts), compute FFT with Hamming window for each,
and save numbered plots to ffts/.
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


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


def sliding_rms(signal: np.ndarray, window_samples: int) -> tuple[np.ndarray, np.ndarray]:
    window_samples = max(1, int(window_samples))
    if window_samples == 1:
        return np.abs(signal), np.arange(signal.size)
    kernel = np.ones(window_samples) / float(window_samples)
    power = np.convolve(signal ** 2, kernel, mode="valid")
    rms = np.sqrt(power)
    idx = np.arange(window_samples - 1, window_samples - 1 + rms.size)
    return rms, idx


def detect_bursts(
    signal: np.ndarray,
    times: np.ndarray,
    fs: float,
    rms_window_s: float = 0.08,
    z_thresh: float = 4.0,
    min_gap_s: float = 0.25,
    min_duration_s: float = 0.10,
) -> list[tuple[float, float]]:
    """Return list of (start_time, end_time) for each detected burst."""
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
    bursts = []
    for s, e in merged:
        t0, t1 = rms_times[s], rms_times[e]
        if t1 - t0 < min_duration_s:
            continue
        bursts.append((t0, t1))
    return bursts


def main():
    df = pd.read_csv("row_session.csv")

    times = df["Timestamp"].to_numpy()
    raw = df["Raw"].to_numpy().astype(float)
    clean = df["Clean_EMG"].to_numpy().astype(float)

    t_rel = times - times[0]
    dt = np.median(np.diff(times))
    fs = 1.0 / dt if dt > 0 else 1.0

    # Preprocess and detect active windows (same pipeline as row_full_analysis)
    cleaned = clean_signal(clean, fs)
    activity = cleaned - np.mean(cleaned)
    bursts = detect_bursts(
        activity,
        t_rel,
        fs,
        rms_window_s=0.08,
        z_thresh=4.0,
        min_gap_s=0.25,
        min_duration_s=0.10,
    )

    if not bursts:
        print("No active windows detected; lower z_thresh or min_duration_s")
        return

    out_dir = Path("ffts")
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, (t0, t1) in enumerate(bursts, start=1):
        mask = (t_rel >= t0) & (t_rel <= t1)
        raw_seg = raw[mask]
        n = len(raw_seg)
        if n < 16:
            continue

        hamming = np.hamming(n)
        raw_windowed = raw_seg * hamming

        fft_vals = np.fft.rfft(raw_windowed)
        fft_mag = np.abs(fft_vals)
        freqs = np.fft.rfftfreq(n, 1.0 / fs)

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(freqs, fft_mag, color="darkorange", linewidth=1.0)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Magnitude")
        ax.set_title(f"FFT of Raw EMG — Window {i} ({t0:.2f}s–{t1:.2f}s, {n} samples)")
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.set_xlim(0, fs / 2)

        plt.tight_layout()
        plt.savefig(out_dir / f"fft_{i:02d}.png", dpi=150)
        plt.close()

    print(f"Saved {len(bursts)} FFT plots to {out_dir}/")


if __name__ == "__main__":
    main()
