set -euo pipefail
pids=()
mkdir -p model data
for f in model.safetensors config.json spiece.model tokenizer.json tokenizer_config.json special_tokens_map.json generation_config.json; do
 (if ! test -s model/$f; then curl -fsSL --retry 2 https://huggingface.co/google/flan-t5-base/resolve/main/$f -o model/$f.part && mv model/$f.part model/$f; fi)&
 pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
ls -l model; sha256sum model/*
