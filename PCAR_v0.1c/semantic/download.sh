set -euo pipefail
pids=()
mkdir -p data
while read -r name url; do
 (curl -fsSL --retry 1 "$url" -o "data/$name.parquet.part" && mv "data/$name.parquet.part" "data/$name.parquet") &
 pids+=("$!")
done < dataurls
for pid in "${pids[@]}"; do wait "$pid"; done
ls -lh data
