#!/bin/bash
# Download VISTA-J weights from GitHub Releases
# Run from repo root: bash scripts/download_weights.sh

set -e

REPO="mishrasankar7/VISTA-J"
RELEASE_TAG="weights-v1"   # ← change when you create the release
WEIGHTS_DIR="weights"

mkdir -p "$WEIGHTS_DIR"

files=(
  "stage1_visdrone_best.pt"
  "stage2_jatayu_best_FINAL.pt"
  "stage3_ijd_best.pt"
  "VISTA-J_Final_Weights.pt"
)

echo "Downloading weights from $REPO @ $RELEASE_TAG ..."
for f in "${files[@]}"; do
  url="https://github.com/$REPO/releases/download/$RELEASE_TAG/$f"
  out="$WEIGHTS_DIR/$f"
  if [ -f "$out" ]; then
    echo "✓ $f already exists, skipping"
  else
    echo "⬇ $f"
    curl -L -o "$out" "$url"
  fi
done

echo "Done. Files in $WEIGHTS_DIR/:"
ls -lh "$WEIGHTS_DIR/"
