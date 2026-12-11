#!/usr/bin/env bash
# Reproducible build and Python experiment patches on the pinned gsplat tree.
set -euo pipefail
NHT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec 9<"$NHT_ROOT/scripts/apply_local_patches.sh"
flock -x 9
for patch in "$NHT_ROOT"/scripts/patches/gsplat-*.patch; do
    if git -C "$NHT_ROOT/gsplat" apply --reverse --check "$patch" >/dev/null 2>&1; then
        echo "Already applied: $(basename "$patch")"
    elif git -C "$NHT_ROOT/gsplat" apply --check "$patch"; then
        git -C "$NHT_ROOT/gsplat" apply "$patch"
        echo "Applied: $(basename "$patch")"
    else
        echo "Cannot apply $(basename "$patch"): the renderer source differs from the expected version." >&2
        exit 1
    fi
done
