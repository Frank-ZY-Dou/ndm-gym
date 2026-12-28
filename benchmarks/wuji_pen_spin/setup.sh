#!/usr/bin/env bash
# Pinned Wuji scene and references. No learned policies are needed.
set -euo pipefail
root="${PEN_ASSETS:-$PWD/data/wuji_pen_spin}"
mkdir -p "$root"
root=$(cd "$root" && pwd)
src="$root/wuji-mjlab"
release=wuji-mjlab-v2026.9.27-assets
if [[ ! -d "$src" ]]; then
    git clone --depth 1 --branch v2026.9.27 https://github.com/wuji-technology/wuji-mjlab.git "$src"
fi
test "$(git -C "$src" rev-parse HEAD)" = 26b99c6338641e8edc17caf87922e6e1767121fa
test -z "$(git -C "$src" status --porcelain --untracked-files=no)"
echo "4f2a7564dd525fcd59990e8798dc974bea06bb69dac2e5b72e2c849be02fcc50  $src/src/wuji_mjlab/assets/robots/wuji_hand2/mjcf/right_mjlab.xml" | sha256sum -c -
bundle="${WUJI_PEN_BUNDLE:-$root/assets.zip}"
sha=b1a23d3329fdcef6bc80114caceda93e1cc26292cded0b36dce62fa7b531f8c8
if [[ ! -f "$bundle" ]]; then
    tmp=$(mktemp "$root/wuji.XXXXXX")
    curl --fail --location --retry 2 "https://github.com/wuji-technology/wuji-mjlab/releases/download/v2026.9.27/$release.zip" -o "$tmp"
    echo "$sha  $tmp" | sha256sum -c -
    mv "$tmp" "$bundle"
fi
echo "$sha  $bundle" | sha256sum -c -
unzip -qn "$bundle" "$release/pen_spin/data/rawdata/clips/03_continuous_multi_axis/*" \
    "$release/pen_spin/data/recipe/03_continuous_multi_axis.json" "$release/LICENSE" "$release/NOTICE" -d "$root"
raw="$root/$release/pen_spin/data/rawdata"
link="$src/src/wuji_mjlab/tasks/pen_spin/data/rawdata"
if [[ ! -e "$link" && ! -L "$link" ]]; then
    mkdir -p "$(dirname "$link")"
    ln -s "$raw" "$link"
fi
test "$link" -ef "$raw" || { echo "Existing Wuji catalog points elsewhere: $link" >&2; exit 1; }
