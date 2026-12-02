#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

STUDYWISE_PYTHON="${STUDYWISE_PYTHON:-python3}"
if ! command -v "$STUDYWISE_PYTHON" >/dev/null || ! command -v npm >/dev/null; then
  echo "Install Python 3.11+ and Node.js 22.12+ with npm before setup." >&2
  exit 1
fi
"$STUDYWISE_PYTHON" -c 'import sys; assert sys.version_info >= (3, 11), "Python 3.11 or newer is required"'
if ! .venv/bin/python -c 'import pip, sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then
  "$STUDYWISE_PYTHON" -m venv .venv
fi
.venv/bin/python -m pip install -r requirements.txt
npm --prefix frontend ci --no-audit --no-fund
npm --prefix frontend run build
