#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if [ ! -x .venv/bin/python ]; then
  echo "Run ./setup.sh to install STUDYWISE AI." >&2
  exit 1
fi
if [ ! -f frontend/dist/index.html ]; then
  if [ ! -d frontend/node_modules ]; then
    echo "Run ./setup.sh to install the dashboard dependencies." >&2
    exit 1
  fi
  npm --prefix frontend run build
fi
.venv/bin/python train.py --ensure
exec .venv/bin/python app.py "$@"
