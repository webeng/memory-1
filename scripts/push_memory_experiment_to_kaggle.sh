#!/usr/bin/env bash
# Build and publish the memory-experiment data as a Kaggle dataset.
# Includes: memory_logs.jsonl, eval_qa.json, control_qa.json
#
# Usage:
#   ./scripts/push_memory_experiment_to_kaggle.sh [dataset-slug] [version-message]
#
# Credentials: use ~/.kaggle/kaggle.json, or pass env vars (no need to create the file):
#   KAGGLE_USERNAME=your_username KAGGLE_KEY=your_key ./scripts/push_memory_experiment_to_kaggle.sh pandi-memory-experiment "initial"
#
# If memory_logs.jsonl or eval_qa.json are missing in data/, they are generated
# with scripts/generate_demo_memory_data.py (synthetic demo data).
# To use real data, run askpandi export first:
#   cd askpandi_api && python scripts/export_memory_experiment_data.py --output-dir ../memory-1/data
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
DATA_DIR="${DATA_DIR:-$PROJECT_DIR/data}"
BUILD_DIR="$PROJECT_DIR/build/kaggle_memory_experiment"
DATASET_SLUG="${1:-pandi-memory-experiment}"
VERSION_MSG="${2:-update}"

KAGGLE_USER="$(kaggle config view 2>/dev/null | grep -E 'username\s*:' | sed 's/.*:\s*//' | tr -d ' \r')"
KAGGLE_USER="${KAGGLE_USER:-$USER}"

mkdir -p "$DATA_DIR"
mkdir -p "$BUILD_DIR"
rm -rf "$BUILD_DIR/$DATASET_SLUG"
mkdir -p "$BUILD_DIR/$DATASET_SLUG"

# Ensure we have all three files
if [[ ! -f "$DATA_DIR/memory_logs.jsonl" ]] || [[ ! -f "$DATA_DIR/eval_qa.json" ]]; then
  echo "Generating demo memory data (memory_logs.jsonl, eval_qa.json)..."
  cd "$PROJECT_DIR"
  python scripts/generate_demo_memory_data.py --output-dir "$DATA_DIR" --num-memories 15
  cd - >/dev/null
fi

if [[ ! -f "$DATA_DIR/control_qa.json" ]]; then
  echo "control_qa.json not found. Run from askpandi_api: export_memory_experiment_data.py --output-dir $DATA_DIR --control-only"
  exit 1
fi

cp "$DATA_DIR/memory_logs.jsonl" "$BUILD_DIR/$DATASET_SLUG/"
cp "$DATA_DIR/eval_qa.json"       "$BUILD_DIR/$DATASET_SLUG/"
cp "$DATA_DIR/control_qa.json"    "$BUILD_DIR/$DATASET_SLUG/"

cat > "$BUILD_DIR/$DATASET_SLUG/dataset-metadata.json" << EOF
{
  "title": "Pandi Memory Experiment (memory-settling)",
  "id": "$KAGGLE_USER/$DATASET_SLUG",
  "licenses": [{"name": "CC0-1.0"}]
}
EOF

echo "Publishing dataset $KAGGLE_USER/$DATASET_SLUG..."
if kaggle datasets list --mine -s "$DATASET_SLUG" 2>/dev/null | grep -q "$KAGGLE_USER/$DATASET_SLUG"; then
  kaggle datasets version -p "$BUILD_DIR/$DATASET_SLUG" -m "$VERSION_MSG" -r zip
else
  echo "Dataset not found — creating new dataset..."
  kaggle datasets create -p "$BUILD_DIR/$DATASET_SLUG" -r zip
fi

echo ""
echo "Done. In your Kaggle notebook:"
echo "  1. Add Input → search for '$DATASET_SLUG' and add it"
echo "  2. Set data path, e.g.:"
echo "     import os; os.environ['DATA_DIR'] = '/kaggle/input/$DATASET_SLUG'"
echo "  Or copy the dataset contents into your memory-1 dataset's data/ folder and use memory-1 as single input."
