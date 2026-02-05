#!/usr/bin/env python3
"""
Warblet transform demo for EMG signals (Filtered).

Includes a Bandpass Filter (20-450Hz) to handle DC offset drops 
and signal railing (saturation) before analysis.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import numpy as np
import pandas as pd

# Import signal processing tools
try:
    from scipy.signal import butter, sosfilt
except ImportError:
    print("Error: 'scipy' is not installed. Please run: pip install scipy")
    exit(1)


@dataclass
class WarbletGrid:
    """Parameter grid for the warblet transform."""
    centers: np.ndarray       # time centers (seconds)
    freqs: np.ndarray         # center frequencies (Hz)
    sigmas: np.ndarray        # Gaussian widths (seconds)
    chirp_rates: np.ndarray   # chirp rates (Hz/s)


# --- SIGNAL PROCESSING FUNCTIONS (NEW) ---

def create_emg_filter(fs: float, low_cut: float = 20.0, high_cut: float = 450.0):
    """
    Creates a bandpass filter (Butterworth, 4th order).
    
    * Low Cut (20Hz): Removes the 'railing' drop and motion artifacts.
    * High Cut (450Hz): Removes high-frequency sensor noise.
    """
    nyquist = 0.5 * fs
    # Ensure high_cut doesn't exceed Nyquist
    if high_cut >= nyquist:
        high_cut = nyquist - 1.0
        
    low = low_cut / nyquist
    high = high_cut / nyquist
    
    # Use Second-Order Sections (sos) for numerical stability
    sos = butter(4, [low, high], btype='bandpass', output='sos')
    return sos


def clean_signal(raw_signal: np.ndarray, fs: float) -> np.ndarray:
    """Apply the bandpass filter to the raw signal."""
    sos = create_emg_filter(fs)
    clean = sosfilt(sos, raw_signal)
    return clean


# --- CORE WARBLET MATH (UNCHANGED) ---

def estimate_sampling_stats(times: np.ndarray) -> tuple[float, float]:
    """Return (fs, dt) using the median interval."""
    if times.size < 2:
        return 1.0, 1.0
    diffs = np.diff(times)
    dt = float(np.median(diffs))
    fs = 1.0 / dt if dt > 0 else 1.0
    return fs, dt


def make_default_grid(times: np.ndarray, fs: float) -> WarbletGrid:
    """Create a grid for the transform."""
    duration = times[-1] - times[0] if times.size else 0.0

    # Time centers
    centers = np.linspace(times[0], times[-1], num=80)

    # Frequencies (EMG focused)
    nyquist = 0.5 * fs
    freqs = np.linspace(0, min(250.0, nyquist), num=48)

    # Gaussian widths
    sigmas = np.linspace(0.5 * (1.0 / fs), max(0.05, duration / 8.0), num=16)

    # Chirp rates
    chirp_rates = np.linspace(-200.0, 200.0, num=9)

    return WarbletGrid(centers=centers, freqs=freqs, sigmas=sigmas, chirp_rates=chirp_rates)


def warblet_atom(t: np.ndarray, t0: float, f0: float, sigma: float, c: float) -> np.ndarray:
    """Generate a complex warblet (chirped Gaussian) atom."""
    tau = t - t0
    envelope = np.exp(-0.5 * (tau / sigma) ** 2) / np.sqrt(sigma * np.sqrt(np.pi))
    phase = np.exp(1j * (2.0 * np.pi * f0 * tau + np.pi * c * tau ** 2))
    return envelope * phase


def warblet_transform(
    signal: np.ndarray,
    times: np.ndarray,
    grid: WarbletGrid,
    dt: float,
) -> np.ndarray:
    """Compute warblet coefficients."""
    n_c = grid.chirp_rates.size
    n_s = grid.sigmas.size
    n_f = grid.freqs.size
    n_t = grid.centers.size
    coeffs = np.empty((n_c, n_s, n_f, n_t), dtype=np.complex128)

    for ic, c in enumerate(grid.chirp_rates):
        for isg, sg in enumerate(grid.sigmas):
            for ifr, f0 in enumerate(grid.freqs):
                for it, t0 in enumerate(grid.centers):
                    atom = warblet_atom(times, t0, f0, sg, c)
                    coeffs[ic, isg, ifr, it] = np.sum(signal * np.conj(atom)) * dt
    return coeffs


def dominant_slice(coeffs: np.ndarray, grid: WarbletGrid) -> tuple[np.ndarray, dict]:
    """Collapse chirp dimension by picking max magnitude."""
    magnitudes = np.abs(coeffs)
    best_chirp_idx = np.argmax(magnitudes, axis=0)
    best_chirp = grid.chirp_rates[best_chirp_idx]
    best_coeff = np.take_along_axis(coeffs, best_chirp_idx[None, ...], axis=0)[0]
    return best_coeff, {"best_chirp_per_bin": best_chirp}


# --- IO AND MAIN ---

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply a warblet transform to EMG data with filtering.")
    parser.add_argument("--input", default="emg_session.csv", help="CSV file with EMG data.")
    parser.add_argument("--signal-column", default="Raw", help="Column to transform.")
    parser.add_argument("--timestamp-column", default="Timestamp", help="Column containing timestamps (seconds).")
    parser.add_argument("--output", default="warblet_coeffs.npz", help="Where to save the coefficient grid.")
    parser.add_argument("--preview", default="preview.png", help="Optional PNG path for a quick magnitude preview.")
    return parser.parse_args()


def load_and_prep_signal(path: str, signal_col: str, ts_col: str):
    """Loads CSV and applies filtering."""
    print(f"Loading {path}...")
    df = pd.read_csv(path)
    
    if ts_col not in df.columns or signal_col not in df.columns:
        raise KeyError(f"Columns not found. Available: {df.columns}")

    times = df[ts_col].to_numpy(dtype=float)
    raw_signal = df[signal_col].to_numpy(dtype=float)

    # Normalize time start
    times = times - times[0]
    
    # Calculate Sampling Rate
    fs, dt = estimate_sampling_stats(times)
    print(f"Detected Sampling Rate: {fs:.1f} Hz")

    # --- APPLY FILTER ---
    print("Applying Bandpass Filter (20-450Hz) to remove DC drops...")
    signal = clean_signal(raw_signal, fs)
    
    return signal, times, fs, dt


def maybe_plot(preview_path: str, centers: np.ndarray, freqs: np.ndarray, magnitudes: np.ndarray) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available; skipping preview plot")
        return

    plt.figure(figsize=(10, 5))
    extent = [centers[0], centers[-1], freqs[0], freqs[-1]]
    
    plt.imshow(
        magnitudes,
        aspect="auto",
        origin="lower",
        extent=extent,
        cmap="magma",
        interpolation="bilinear"
    )
    plt.colorbar(label="|warblet coeff|")
    plt.title("EMG Warblet Transform (Filtered)")
    plt.xlabel("Time center (s)")
    plt.ylabel("Frequency (Hz)")
    plt.tight_layout()
    plt.savefig(preview_path, dpi=150)
    plt.close()


def main() -> None:
    args = parse_args()
    
    # Load and Filter
    signal, times, fs, dt = load_and_prep_signal(args.input, args.signal_column, args.timestamp_column)

    # Generate Grid
    grid = make_default_grid(times, fs)
    
    # Run Transform
    print("Computing Warblet coefficients (this may take a moment)...")
    coeffs = warblet_transform(signal, times, grid, dt)

    # Process Results
    best_coeff, aux = dominant_slice(coeffs, grid)
    mag = np.abs(best_coeff).max(axis=0)

    # Save
    np.savez(
        args.output,
        coeffs=coeffs,
        best_coeff=best_coeff,
        best_chirp_per_bin=aux["best_chirp_per_bin"],
        centers=grid.centers,
        freqs=grid.freqs,
        sigmas=grid.sigmas,
        chirp_rates=grid.chirp_rates,
        fs=fs,
        dt=dt,
    )
    print(f"Saved warblet coefficients to {args.output}")

    if args.preview:
        maybe_plot(args.preview, grid.centers, grid.freqs, mag)
        print(f"Wrote preview heatmap to {args.preview}")


if __name__ == "__main__":
    main()
