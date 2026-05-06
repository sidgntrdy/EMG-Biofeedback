#!/usr/bin/env bash
# Run sample rate calc on every CSV in march_2_data/ and save output to same-name .txt there.
set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DATA_DIR="$SCRIPT_DIR/march_2_data"
for csv in "$DATA_DIR"/*.csv; do
  [ -f "$csv" ] || continue
  out="${csv%.csv}.txt"
  echo "Running: $csv -> $out"
  python3 "$SCRIPT_DIR/calculate_sample_rate.py" "$csv" > "$out"
done
echo "Done."
