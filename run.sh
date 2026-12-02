#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
if [[ ! -x .venv/bin/python ]]; then
  echo "Virtual environment missing. Run ./setup.sh first." >&2
  exit 1
fi
if [[ ! -f student-mat.csv ]]; then
  echo "student-mat.csv is missing. Place the UCI mathematics CSV beside app.py." >&2
  exit 1
fi
if [[ ! -f models/studywise_models.joblib ]]; then
  echo "Model artifacts not found; training from the local dataset..."
  .venv/bin/python train.py
fi
exec .venv/bin/python -m streamlit run app.py --server.address 0.0.0.0 --server.headless true
