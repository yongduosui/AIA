#!/bin/sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec python3 "$here/../../../../scripts/reproduce.py" --config "$here/config.yaml" "$@"
