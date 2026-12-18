#!/bin/bash
# Download VISTA-J weights from GitHub Releases
# Run from repo root: bash scripts/download_weights.sh

set -e

REPO="mishrasanskar7/VISTA-J"
RELEASE_TAG="weights-v1"   # ← change when you create the release
WEIGHTS_DIR="weights"

mkdir -p "$WEIGHTS_DIR"

files=(
  "stage2_jatayu_best_FINAL.zip"
  "stage3_ijd_best.zip"
  "stage3_ijd_last.zip"
  "vista_j_final.zip"
)

echo "Downloading weights from $REPO @ $RELEASE_TAG ..."
for f in "${files[@]}"; do
  url="https://github.com/$REPO/releases/download/$RELEASE_TAG/$f"
  out="$WEIGHTS_DIR/$f"
  if [ -f "$out" ]; then
    echo "✓ $f already exists, skipping"
  else
    echo "↓ $f"
    curl -L -o "$out" "$url"
  fi

  if [[ "$f" == *.zip ]]; then
    echo "Extracting $f..."
    unzip -o "$out" -d "$WEIGHTS_DIR"
  fi
done

echo "Done. Files in $WEIGHTS_DIR/:"
ls -lh "$WEIGHTS_DIR/"
