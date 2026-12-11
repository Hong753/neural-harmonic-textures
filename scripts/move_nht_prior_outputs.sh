#!/usr/bin/env bash
# Stop prior exporters before moving their outputs. GNU mv supports cross-filesystem moves.
set -euo pipefail

fail() { echo "$*" >&2; exit 1; }
if (( $# < 3 )); then
    echo "Usage: bash scripts/move_nht_prior_outputs.sh OLD_SCENE_CACHE NEW_PRIORS_ROOT EXPORT_NAME [EXPORT_NAME ...]" >&2
    exit 2
fi
for root in "$1" "$2"; do
    [[ "$root" == /* ]] || fail "Expected an absolute directory path: $root"
    if [[ -e "$root" || -L "$root" ]]; then
        [[ -d "$root" ]] || fail "Expected a directory: $root"
    fi
done
old_root="$(realpath -m -- "$1")"
new_root="$(realpath -m -- "$2")"
shift 2
if [[ "$old_root" == / || "$new_root" == / || "$new_root/" == "$old_root/"* || "$old_root/" == "$new_root/"* ]]; then
    fail "The old and new roots must be separate, non-nested directories."
fi

# Check every requested export before moving the first one.
declare -A checked=()
to_move=()
for name in "$@"; do
    [[ "$name" =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]] || fail "Expected an export directory name: $name"
    [[ ! -v "checked[$name]" ]] || continue
    checked[$name]=1
    old="$old_root/$name"
    new="$new_root/$name"
    [[ ! -L "$new" ]] || fail "The destination is a symlink: $new"
    if [[ -e "$new" && ! -d "$new" ]]; then fail "The destination is not a directory: $new"; fi
    if [[ -L "$old" ]]; then
        [[ -d "$new" && "$old" -ef "$new" ]] || fail "Unexpected legacy symlink: $old"
        echo "Already moved: $new"
    elif [[ ! -e "$old" ]]; then
        echo "No legacy export at $old"
    else
        [[ -d "$old" ]] || fail "The legacy export is not a directory: $old"
        [[ ! -e "$new" ]] || fail "Both directories exist; refusing to merge: $old and $new"
        to_move+=("$name")
    fi
done

if (( ${#to_move[@]} )); then mkdir -p -- "$new_root"; fi
for name in "${to_move[@]}"; do
    old="$old_root/$name"
    new="$new_root/$name"
    mv -nT -- "$old" "$new"
    [[ ! -e "$old" && ! -L "$old" && -d "$new" ]] || fail "Move incomplete; inspect $old and $new"
    # Saved prior provenance and previously printed paths can still refer to the old location.
    ln -sT -- "$new" "$old" || fail "Moved to $new but could not create the compatibility link at $old"
    echo "Moved $old to $new"
done
