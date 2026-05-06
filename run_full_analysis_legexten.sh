#!/usr/bin/env bash
# Run row_full_analysis.py on every emg_legexten*.csv in march_2_data/.
# Each run writes to <stem>_output/ in the same folder (e.g. emg_legexten_set1_77kg_output/).
set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DATA_DIR="$SCRIPT_DIR/march_2_data"
for csv in "$DATA_DIR"/emg_legexten*.csv; do
  [ -f "$csv" ] || continue
  echo "Running full analysis: $csv"
  python3 "$SCRIPT_DIR/row_full_analysis.py" "$csv"
done
echo "Done."
