#!/usr/bin/env bash
# Link teacher features stored separately from the AC4 images and labels.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SRC="$ROOT/data/AC3-AC4_new"
DST="$ROOT/data/AC3-AC4"
missing=0
for name in AC4_features.h5 AC4_embeddings.h5; do
    if [[ -f "$DST/$name" ]]; then
        continue
    fi
    if [[ -f "$SRC/$name" ]]; then
        mkdir -p "$DST"
        ln -s "../AC3-AC4_new/$name" "$DST/$name"
        echo "Linked $name"
    else
        echo "Missing $name in $DST and $SRC" >&2
        missing=1
    fi
done
exit "$missing"
