#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
VENV="$DIR/venv"
SCRIPT="$DIR/run_3channel_analysis.py"
DATA_DIR="$DIR/march_2_data"

source "$VENV/bin/activate"

for csv in "$DATA_DIR"/emg_3[Cc]hannel*.csv; do
    echo "========================================="
    echo "Processing: $csv"
    echo "========================================="
    python3 "$SCRIPT" "$csv"
    echo ""
done

echo "Done – all 3-channel files processed."
