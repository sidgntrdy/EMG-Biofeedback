#!/usr/bin/env python3
"""Calculate the sample rate of EMG data and LED update rate from CSV using timestamps."""

import argparse
import csv
from pathlib import Path


def _stats(dt):
    """Return (mean, median, std) of list dt in seconds."""
    n = len(dt)
    if n == 0:
        return None, None, None
    mean_dt = sum(dt) / n
    dt_sorted = sorted(dt)
    median_dt = dt_sorted[n // 2] if n % 2 else (dt_sorted[n // 2 - 1] + dt_sorted[n // 2]) / 2
    variance = sum((x - mean_dt) ** 2 for x in dt) / n
    std_dt = variance ** 0.5
    return mean_dt, median_dt, std_dt


def main():
    parser = argparse.ArgumentParser(description="Calculate sample rate from EMG CSV timestamps.")
    parser.add_argument("csv_path", type=Path, help="Path to the CSV file")
    args = parser.parse_args()
    csv_path = args.csv_path.resolve()

    if not csv_path.exists():
        raise SystemExit(f"File not found: {csv_path}")

    timestamps = []
    led_update_timestamps = []
    has_led = False

    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        if "LED_UPDATE" in fieldnames:
            has_led = True
        for row in reader:
            ts = float(row["Timestamp"])
            timestamps.append(ts)
            if has_led and row.get("LED_UPDATE", "").strip().lower() == "yes":
                led_update_timestamps.append(ts)

    # --- Data sample rate ---
    dt = [timestamps[i + 1] - timestamps[i] for i in range(len(timestamps) - 1)]
    mean_dt, median_dt, std_dt = _stats(dt)
    sample_rate_hz = 1.0 / mean_dt if mean_dt else 0
    duration_s = timestamps[-1] - timestamps[0] if timestamps else 0

    print(f"Sample rate from {csv_path.name}")
    print("=" * 50)
    print(f"  Samples:        {len(timestamps):,}")
    print(f"  Duration:       {duration_s:.3f} s")
    print(f"  Mean Δt:        {mean_dt * 1000:.4f} ms")
    print(f"  Sample rate:    {sample_rate_hz:.2f} Hz")
    print()
    print("Interval statistics (ms):")
    print(f"  Min:            {min(dt) * 1000:.4f}")
    print(f"  Max:            {max(dt) * 1000:.4f}")
    print(f"  Median:         {median_dt * 1000:.4f}")
    print(f"  Std:            {std_dt * 1000:.4f}")

    # --- LED update rate (when LED_UPDATE column present) ---
    if has_led and len(led_update_timestamps) >= 2:
        led_dt = [led_update_timestamps[i + 1] - led_update_timestamps[i] for i in range(len(led_update_timestamps) - 1)]
        led_mean, led_median, led_std = _stats(led_dt)
        led_rate_hz = 1.0 / led_mean if led_mean else 0
        led_duration = led_update_timestamps[-1] - led_update_timestamps[0]

        print()
        print("LED update rate")
        print("=" * 50)
        print(f"  LED updates:    {len(led_update_timestamps):,}")
        print(f"  Span:           {led_duration:.3f} s")
        print(f"  Mean Δt:        {led_mean * 1000:.4f} ms")
        print(f"  Update rate:    {led_rate_hz:.2f} Hz")
        print()
        print("LED interval statistics (ms):")
        print(f"  Min:            {min(led_dt) * 1000:.4f}")
        print(f"  Max:            {max(led_dt) * 1000:.4f}")
        print(f"  Median:         {led_median * 1000:.4f}")
        print(f"  Std:            {led_std * 1000:.4f}")
    elif has_led:
        print()
        print("LED update rate: not enough LED updates (need at least 2)")

    return sample_rate_hz


if __name__ == "__main__":
    main()
