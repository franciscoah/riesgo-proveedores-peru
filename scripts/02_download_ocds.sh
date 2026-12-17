#!/bin/bash
# Paso 2: descarga OCDS OECE (OCP registry, publicación 135) 2019-2026, reanudable.
cd "$(dirname "$0")/../data/ocds" || exit 1
for y in 2019 2020 2021 2022 2023 2024 2025 2026; do
  for try in 1 2 3 4 5; do
    curl -sSL -C - --retry 3 -o "$y.jsonl.gz" "https://data.open-contracting.org/en/publication/135/download?name=$y.jsonl.gz" && break
    sleep 5
  done
  echo "$(date +%T) $y listo $(stat -c %s $y.jsonl.gz)" >> download.log
done
echo "$(date +%T) FIN" >> download.log
