"""
emg_jump.py - Press SPACEBAR when EMG signal enters the YELLOW zone.

Mirrors the threshold logic from EMGPlotter.ino:
  - Reads Muscle_Envelope from Arduino serial output
  - Replicates the ledLevel calculation
  - Yellow zone: 20%–80% of LED_COUNT
  - Single spacebar press on zone entry (rising-edge trigger)

Requirements:
    pip install pyserial pynput

Usage:
    python emg_jump.py [COM_PORT]
    e.g.: python emg_jump.py COM3
"""

import sys
import re
import serial
import serial.tools.list_ports
from pynput.keyboard import Key, Controller

# ── Match these to your Arduino sketch ──────────────────────────────────────
LED_COUNT  = 49
SIGNAL_MIN = 760   # relaxed ADC value (signalMin in .ino)
SIGNAL_MAX = 400   # flexed  ADC value (signalMax in .ino)
BAUD_RATE  = 115200
# ────────────────────────────────────────────────────────────────────────────

keyboard = Controller()


def arduino_map(value, in_min, in_max, out_min, out_max):
    """Equivalent of Arduino's map() – linear remap, no clamping."""
    return (value - in_min) * (out_max - out_min) / (in_max - in_min) + out_min


def get_led_level(smoothed: float) -> int:
    """Replicates the Arduino ledLevel calculation exactly."""
    mapped = arduino_map(smoothed, SIGNAL_MIN, SIGNAL_MAX, 0, LED_COUNT)
    clamped = max(0, min(int(mapped), LED_COUNT))
    return LED_COUNT - clamped - 1


def classify_zone(led_level: int) -> str:
    if led_level < LED_COUNT * 0.2:
        return "RED"          # top-intensity burst
    elif led_level < LED_COUNT * 0.8:
        return "YELLOW"       # mid-range — triggers jump
    else:
        return "GREEN"        # relaxed


def pick_port(arg: str | None) -> str:
    available = [p.device for p in serial.tools.list_ports.comports()]

    if arg:
        return arg

    if not available:
        sys.exit("No COM ports detected. Is the Arduino plugged in?")

    if len(available) == 1:
        print(f"Auto-selected: {available[0]}")
        return available[0]

    print("Available ports:")
    for i, p in enumerate(available):
        print(f"  [{i}] {p}")
    choice = input(f"Select port (0–{len(available)-1}): ").strip()
    try:
        return available[int(choice)]
    except (ValueError, IndexError):
        sys.exit("Invalid selection.")


def main():
    port = pick_port(sys.argv[1] if len(sys.argv) > 1 else None)

    print(f"\nConnecting to {port} at {BAUD_RATE} baud …")
    try:
        ser = serial.Serial(port, BAUD_RATE, timeout=1)
    except serial.SerialException as e:
        sys.exit(f"Could not open port: {e}")

    print("Connected.  Spacebar fires when signal enters YELLOW zone.")
    print("Press Ctrl+C to quit.\n")

    in_yellow = False

    try:
        while True:
            raw = ser.readline()
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line:
                continue

            m = re.search(r"Muscle_Envelope:([\d.]+)", line)
            if not m:
                continue

            envelope  = float(m.group(1))
            raw_match = re.search(r"Raw_Signal:(\d+)", line)
            raw_val   = int(raw_match.group(1)) if raw_match else "?"
            level     = get_led_level(envelope)
            zone      = classify_zone(level)

            # Rising-edge trigger: only fire once per yellow entry
            if zone == "YELLOW" and not in_yellow:
                keyboard.press(Key.space)
                keyboard.release(Key.space)
                print(f"raw={raw_val}  envelope={envelope:.1f}  zone={zone}  !SPACE!")
                in_yellow = True
            else:
                print(f"raw={raw_val}  envelope={envelope:.1f}  zone={zone}")
                if zone != "YELLOW":
                    in_yellow = False

    except KeyboardInterrupt:
        print("\n\nExiting.")
    finally:
        if ser.is_open:
            ser.close()


if __name__ == "__main__":
    main()
