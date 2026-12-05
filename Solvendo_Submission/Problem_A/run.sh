#!/usr/bin/env bash
# usage: ./run.sh register_a.csv register_b.csv matches.csv
# Offline: if the dependencies are missing, they are installed from ./wheelhouse* into ./.venv (no internet).
set -euo pipefail
if [[ $# -ne 3 ]]; then echo "Usage: ./run.sh register_a.csv register_b.csv matches.csv" >&2; exit 2; fi
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=python3
DEPS='import numpy, scipy, pandas, sklearn, rapidfuzz, sparse_dot_topn'
if ! "$PY" -c "$DEPS" 2>/dev/null; then
  if [[ -x "$HERE/.venv/bin/python" ]] && "$HERE/.venv/bin/python" -c "$DEPS" 2>/dev/null; then
    PY="$HERE/.venv/bin/python"
  else
    MINOR="$("$PY" -c 'import sys; print(f"{sys.version_info[0]}{sys.version_info[1]}")')"
    WH="$HERE/wheelhouse$MINOR"; [[ "$MINOR" == "311" ]] && WH="$HERE/wheelhouse"
    [[ -d "$WH" ]] || { echo "No offline wheels for Python $MINOR (have 3.11 and 3.12). See SETUP.md" >&2; exit 3; }
    echo "Installing dependencies offline from $WH ..." >&2
    "$PY" -m venv "$HERE/.venv"
    "$HERE/.venv/bin/python" -m pip install --no-index --find-links="$WH" -r "$HERE/requirements.txt" >&2
    PY="$HERE/.venv/bin/python"
  fi
fi
"$PY" "$HERE/reconcile.py" "$1" "$2" "$3"
"$PY" "$HERE/check_format.py" "$3"
