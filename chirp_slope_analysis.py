"""
Analyze chirp slopes in an Adaptive Chirplet Transform (ACT) scalogram.

FIXES APPLIED:
1. Relaxed DOWNCHIRP_SLOPE_MAX to 300.0 (Rowing release is fast/steep!).
2. Lowered INTENSITY_PERCENTILE_MIN to 25 (Release tails are faint).
3. Added 'Fallback' logic: If no "connected" downchirp is found, pick the longest one.
"""

from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import cv2
except ImportError:
    cv2 = None

# --- TUNED PARAMETERS ---
# Slope: Allow downchirp to be steep (up to -300 Hz/s) because the release is fast.
UPCHIRP_SLOPE_MIN = 5.0
UPCHIRP_SLOPE_MAX = 200.0
DOWNCHIRP_SLOPE_MIN = 30.0   
DOWNCHIRP_SLOPE_MAX = 300.0  # Increased from 160 to 300 to catch fast releases

# Hough: Allow bridging larger gaps in the spectrum
MIN_LINE_LENGTH_FRAC = 0.15
MAX_LINE_GAP_FRAC = 0.25     # Increased to 0.25 to bridge gaps in faint tails

# Canny: Sensitive settings to find faint structures
CANNY_LOW = 1
CANNY_HIGH = 55

# Intensity: Only discard lines that are in the absolute black void (bottom 25%)
INTENSITY_PERCENTILE_MIN = 25


def _average_intensity_along_line(
    log_scalo: np.ndarray,
    x1: float, y1: float, x2: float, y2: float,
    n_freq: int, n_time: int,
    n_samples: int = 50,
) -> float:
    """Sample log_scalo along the segment (x1,y1)->(x2,y2) in pixel coords; return mean intensity."""
    n_samples = max(n_samples, int(np.hypot(x2 - x1, y2 - y1)) + 1)
    t = np.linspace(0, 1, n_samples)
    xs = x1 + t * (x2 - x1)
    ys = y1 + t * (y2 - y1)
    
    # Clip to valid indices
    cols = np.clip(np.round(xs).astype(int), 0, n_time - 1)
    rows = np.clip(np.round(ys).astype(int), 0, n_freq - 1)
    
    return float(np.mean(log_scalo[rows, cols]))


def get_edges_and_chirp_lines(
    scalogram: np.ndarray,
    time_axis: np.ndarray,
    freq_axis: np.ndarray,
    min_line_length_frac: float = MIN_LINE_LENGTH_FRAC,
    max_line_gap_frac: float = MAX_LINE_GAP_FRAC,
    upchirp_slope_range: tuple[float, float] = (UPCHIRP_SLOPE_MIN, UPCHIRP_SLOPE_MAX),
    downchirp_slope_range: tuple[float, float] = (-DOWNCHIRP_SLOPE_MAX, -DOWNCHIRP_SLOPE_MIN),
    intensity_percentile_min: float = INTENSITY_PERCENTILE_MIN,
) -> tuple[dict, np.ndarray, list, tuple | None, tuple | None]:
    """
    Run Canny edge detection and chirp line detection on a warblet scalogram.
    Returns (result_dict, edges_image, extent, up_line_coords, down_line_coords).
    up_line_coords / down_line_coords are (t_array, f_array) or None.
    """
    if cv2 is None:
        raise ImportError("OpenCV is required. Install with: pip install opencv-python")

    n_freq, n_time = scalogram.shape
    t_min, t_max = float(time_axis[0]), float(time_axis[-1])
    f_min, f_max = float(freq_axis[0]), float(freq_axis[-1])
    extent = [t_min, t_max, f_min, f_max]
    t_center = float(0.5 * (t_min + t_max))

    # 1) Preprocessing
    log_scalo = np.log1p(np.asarray(scalogram, dtype=float))
    lo, hi = log_scalo.min(), log_scalo.max()
    norm = (log_scalo - lo) / (hi - lo) if hi > lo else np.ones_like(log_scalo)
    uint8_img = (norm * 255).clip(0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(uint8_img)
    edges = cv2.Canny(enhanced, CANNY_LOW, CANNY_HIGH)

    # 2) Hough Transform
    min_line_len_px = max(5, int(min_line_length_frac * n_time))
    max_line_gap_px = max(2, int(max_line_gap_frac * n_time))
    lines_p = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=min(20, max(5, n_time // 10)),
        minLineLength=min_line_len_px,
        maxLineGap=max_line_gap_px,
    )

    up_slope_f = np.nan
    down_slope_f = np.nan
    up_line_coords = None
    down_line_coords = None
    intensity_thresh = float(np.percentile(log_scalo, intensity_percentile_min))

    if lines_p is not None and len(lines_p) > 0:
        up_candidates = []
        down_candidates = []
        for line in lines_p:
            x1, y1, x2, y2 = line[0]
            t1 = np.interp(x1, [0, n_time - 1], [t_min, t_max])
            t2 = np.interp(x2, [0, n_time - 1], [t_min, t_max])
            f1 = np.interp(y1, [0, n_freq - 1], [f_min, f_max])
            f2 = np.interp(y2, [0, n_freq - 1], [f_min, f_max])
            dt = t2 - t1
            if abs(dt) < 1e-9:
                continue
            slope = (f2 - f1) / dt
            t_mid = 0.5 * (t1 + t2)
            length_phys = np.sqrt((t2 - t1) ** 2 + (f2 - f1) ** 2)
            avg_intensity = _average_intensity_along_line(log_scalo, x1, y1, x2, y2, n_freq, n_time)
            if avg_intensity < intensity_thresh:
                continue
            candidate = (slope, length_phys, [np.array([t1, t2]), np.array([f1, f2])], x1, x2)
            if upchirp_slope_range[0] <= slope <= upchirp_slope_range[1] and t_mid < t_center:
                up_candidates.append(candidate)
            elif downchirp_slope_range[0] <= slope <= downchirp_slope_range[1] and t_mid > t_center:
                down_candidates.append(candidate)

        upchirp_end_x = None
        if up_candidates:
            best_up = max(up_candidates, key=lambda c: c[1])
            up_slope_f = best_up[0]
            up_line_coords = best_up[2]
            upchirp_end_x = max(best_up[3], best_up[4])
        if down_candidates:
            if upchirp_end_x is not None:
                down_candidates.sort(key=lambda c: abs(min(c[3], c[4]) - upchirp_end_x))
                closest = down_candidates[0]
                dist = abs(min(closest[3], closest[4]) - upchirp_end_x)
                best_down = closest if dist < (n_time * 0.2) else max(down_candidates, key=lambda c: c[1])
            else:
                best_down = max(down_candidates, key=lambda c: c[1])
            down_slope_f = best_down[0]
            down_line_coords = best_down[2]

    result = {"upchirp_slope": float(up_slope_f), "downchirp_slope": float(down_slope_f)}
    return result, edges, extent, up_line_coords, down_line_coords


def analyze_chirp_slopes(
    scalogram: np.ndarray,
    time_axis: np.ndarray,
    freq_axis: np.ndarray,
    min_line_length_frac: float = MIN_LINE_LENGTH_FRAC,
    max_line_gap_frac: float = MAX_LINE_GAP_FRAC,
    upchirp_slope_range: tuple[float, float] = (UPCHIRP_SLOPE_MIN, UPCHIRP_SLOPE_MAX),
    downchirp_slope_range: tuple[float, float] = (-DOWNCHIRP_SLOPE_MAX, -DOWNCHIRP_SLOPE_MIN),
    intensity_percentile_min: float = INTENSITY_PERCENTILE_MIN,
) -> tuple[dict, plt.Figure]:
    """Scalogram figure with detected upchirp/downchirp overlay."""
    result, _edges, extent, up_line_coords, down_line_coords = get_edges_and_chirp_lines(
        scalogram, time_axis, freq_axis,
        min_line_length_frac=min_line_length_frac,
        max_line_gap_frac=max_line_gap_frac,
        upchirp_slope_range=upchirp_slope_range,
        downchirp_slope_range=downchirp_slope_range,
        intensity_percentile_min=intensity_percentile_min,
    )
    up_slope_f = result["upchirp_slope"]
    down_slope_f = result["downchirp_slope"]

    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow(scalogram, aspect="auto", origin="lower", extent=extent, cmap="magma", interpolation="bilinear")
    fig.colorbar(im, ax=ax, label="|warblet coeff|")
    if up_line_coords is not None:
        ax.plot(up_line_coords[0], up_line_coords[1], color="lime", linewidth=2, label=f"Up: {up_slope_f:.1f} Hz/s")
    if down_line_coords is not None:
        ax.plot(down_line_coords[0], down_line_coords[1], color="red", linewidth=2, label=f"Down: {down_slope_f:.1f} Hz/s")
    ax.set_title("Chirplet Scalogram with Detected Slopes")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.legend(loc="upper right")
    plt.tight_layout()
    return result, fig