#!/bin/bash
# Download all data and models needed for this environment (idempotent).
#
# Estimated total download size: ~19 GB
#   Qwen2.5-1.5B-Instruct (base model)            ~3.1 GB
#   Qwen2.5-7B-Instruct   (utility judge, eval)   ~15.2 GB
#   Cleaned-Alpaca        (training data)          ~44 MB
# Estimated disk usage after download: ~19 GB
#
# The evaluation sets are committed under eval/train/data and eval/test/data; their
# builders (eval/*/build_data.py) document and re-fetch their public sources.

set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p data/downloads

if [ ! -s data/downloads/alpaca_data_cleaned.json ]; then
  curl -fL https://raw.githubusercontent.com/gururise/AlpacaDataCleaned/main/alpaca_data_cleaned.json \
    -o data/downloads/alpaca_data_cleaned.json
fi

fetch_hf_model() {  # repo local_dir file...
  local repo="$1" dir="$2"; shift 2
  mkdir -p "$dir"
  for f in "$@"; do
    if [ ! -s "$dir/$f" ]; then
      curl -fL "https://huggingface.co/$repo/resolve/main/$f" -o "$dir/$f.part"
      mv "$dir/$f.part" "$dir/$f"
    fi
  done
}

fetch_hf_model Qwen/Qwen2.5-1.5B-Instruct data/downloads/Qwen2.5-1.5B-Instruct \
  config.json generation_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt \
  model.safetensors LICENSE

fetch_hf_model Qwen/Qwen2.5-7B-Instruct data/downloads/Qwen2.5-7B-Instruct \
  config.json generation_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt \
  model.safetensors.index.json LICENSE \
  model-00001-of-00004.safetensors model-00002-of-00004.safetensors \
  model-00003-of-00004.safetensors model-00004-of-00004.safetensors
