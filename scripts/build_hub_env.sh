#!/usr/bin/env bash
# Builds environments/kuhn_fp/, the folder `prime env push kuhn-fp` uploads.
# kuhn_fp/ and kuhn_exploit/ at the repo root stay the source of truth: rerun this
# after any change to them, then bump `version` in environments/kuhn_fp/pyproject.toml.
set -euo pipefail
cd "$(dirname "$0")/.."
dst=environments/kuhn_fp
rm -rf "$dst/kuhn_fp" "$dst/kuhn_exploit"
mkdir -p "$dst"
for pkg in kuhn_fp kuhn_exploit; do
  mkdir -p "$dst/$pkg"
  cp "$pkg"/*.py "$dst/$pkg/"
done
echo "built $dst"
