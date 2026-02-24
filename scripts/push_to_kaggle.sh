#!/usr/bin/env bash
# Package and publish memory-1 to Kaggle Datasets API.
# Requires: kaggle CLI, ~/.kaggle/kaggle.json
# Usage: ./scripts/push_to_kaggle.sh [dataset-slug] [version-message]

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="$PROJECT_DIR/build/kaggle_package"
DATASET_SLUG="${1:-memory-1}"
VERSION_MSG="${2:-update}"

# Use Kaggle username (e.g. joanfihu), not $USER, so create/version succeeds
KAGGLE_USER="$(kaggle config view 2>/dev/null | grep -E 'username\s*:' | sed 's/.*:\s*//' | tr -d ' \r')"
KAGGLE_USER="${KAGGLE_USER:-$USER}"

mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"
rm -rf memory_1 memory-1 2>/dev/null || true

mkdir -p memory-1
cp -r "$PROJECT_DIR/memory_1" "memory-1/"
cp "$PROJECT_DIR/requirements.txt" "memory-1/" 2>/dev/null || true

# Kaggle expects dataset-metadata.json inside the path passed to -p
cat > memory-1/dataset-metadata.json << EOF
{
  "title": "memory-1",
  "id": "$KAGGLE_USER/$DATASET_SLUG",
  "licenses": [{"name": "CC0-1.0"}]
}
EOF

echo "Publishing dataset $DATASET_SLUG..."
# Check if this exact dataset already exists under our account
if kaggle datasets list --mine -s "$DATASET_SLUG" 2>/dev/null | grep -q "$KAGGLE_USER/$DATASET_SLUG"; then
  kaggle datasets version -p "$BUILD_DIR/memory-1" -m "$VERSION_MSG" -r zip
else
  echo "Dataset not found under $KAGGLE_USER — creating new dataset..."
  kaggle datasets create -p "$BUILD_DIR/memory-1" -r zip
fi

echo ""
echo "Done. Add this dataset to your Kaggle notebook, then:"
echo "  import sys; sys.path.insert(0, '/kaggle/input/datasets/$KAGGLE_USER/$DATASET_SLUG')"
echo "  import memory_1"
