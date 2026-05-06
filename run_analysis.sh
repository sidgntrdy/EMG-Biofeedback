#!/usr/bin/env sh
set -eu

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PY="$SCRIPT_DIR/row_full_analysis.py"

usage() {
    echo "Usage: $0 <input_csv> [--output-dir DIR]"
    echo "  Runs row_full_analysis.py (Python) and reports wall-clock runtime."
    exit 1
}

[ $# -lt 1 ] && usage
[ ! -f "$PY" ] && { echo "Script not found: $PY"; exit 1; }
[ ! -f "$1" ]  && { echo "Input file not found: $1"; exit 1; }

echo "=== row_full_analysis.py ==="
echo "Input:  $1"
echo "Args:   $*"
echo "---"

START=$(date +%s%N 2>/dev/null) || START=""

python3 "$PY" "$@"

END=$(date +%s%N 2>/dev/null) || END=""

echo "---"
if [ -n "$START" ] && [ -n "$END" ]; then
    ELAPSED_NS=$(( END - START ))
    ELAPSED_MS=$(( ELAPSED_NS / 1000000 ))
    ELAPSED_S=$(awk "BEGIN { printf \"%.3f\", $ELAPSED_NS / 1e9 }")
    echo "Runtime: ${ELAPSED_S}s  (${ELAPSED_MS}ms)"
else
    echo "Runtime: (nanosecond timing unavailable on this platform)"
fi
