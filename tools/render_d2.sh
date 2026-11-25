#!/usr/bin/env bash
set -euo pipefail

usage() {
  printf 'Usage: %s FILE.d2 [FILE.d2 ...]\nRenders each file to a neighboring .svg. Stops on the first error.\n' "${0##*/}"
}

if [[ $# -eq 1 && ( $1 == -h || $1 == --help ) ]]; then
  usage
  exit 0
fi
if [[ $# -eq 0 ]]; then
  usage >&2
  exit 2
fi
if ! command -v d2 >/dev/null 2>&1; then
  printf 'Error: D2 CLI (d2) not found on PATH. Install it or add its bin directory to PATH.\n' >&2
  exit 127
fi

defaults=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../assets" && pwd)/d2-defaults.d2
[[ -r $defaults ]] || { printf 'Error: cannot read %s\n' "$defaults" >&2; exit 1; }

# Stage on the destination filesystem so a successful render can replace the SVG atomically.
tmp_dir=''
trap 'if [[ -n "$tmp_dir" ]]; then rm -rf -- "$tmp_dir"; fi' EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

for source in "$@"; do
  if [[ $source != *.d2 || ! -f $source ]]; then
    printf 'Error: expected an existing .d2 source file: %s\n' "$source" >&2
    exit 2
  fi
  # Prefix relative paths so even a filename beginning with "-" is a positional argument.
  [[ $source == /* ]] || source=./$source
  output=${source%.d2}.svg
  if [[ -d $output ]]; then
    printf 'Error: SVG destination is a directory: %s\n' "$output" >&2
    exit 1
  fi

  tmp_dir=$(mktemp -d "${output%/*}/.render-d2.XXXXXXXX")
  staged=$tmp_dir/${output##*/}
  staged_path=$staged
  [[ $staged_path == /* ]] || staged_path=$PWD/$staged_path
  # Resolve relative D2 imports from the source directory when reading stdin.
  if ! (cd -- "$(dirname -- "$source")" &&
    { cat -- "$defaults" && printf '\n' && cat -- "./${source##*/}"; } | d2 - "$staged_path"); then
    printf 'Error: D2 failed to render %s\n' "$source" >&2
    exit 1
  fi
  if [[ ! -f $staged || ! -s $staged ]]; then
    printf 'Error: D2 did not produce a single SVG file for %s\n' "$source" >&2
    exit 1
  fi

  mv -f -- "$staged" "$output"
  rm -rf -- "$tmp_dir"
  tmp_dir=''
  printf 'Rendered %s\n' "$output"
done
