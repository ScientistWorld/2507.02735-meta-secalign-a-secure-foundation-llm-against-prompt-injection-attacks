#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: ~3.2 GB
# Estimated disk usage after extraction: ~3.3 GB
#
# This script is intentionally workspace-local for portability: a fresh
# clone can run it and populate data/downloads/ without relying on any
# machine-specific cache.

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p data/downloads

if [ ! -e data/downloads/alpaca_data_cleaned.json ]; then
  curl -L \
    https://raw.githubusercontent.com/gururise/AlpacaDataCleaned/main/alpaca_data_cleaned.json \
    -o data/downloads/alpaca_data_cleaned.json
fi

if [ ! -e data/downloads/Qwen2.5-1.5B-Instruct ]; then
  python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="Qwen/Qwen2.5-1.5B-Instruct",
    local_dir="data/downloads/Qwen2.5-1.5B-Instruct",
    local_dir_use_symlinks=False,
)
PY
fi
