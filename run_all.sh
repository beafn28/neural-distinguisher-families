#!/usr/bin/env bash
set -euo pipefail

DEVICE="${1:-cuda}"
shift || true
EXTRA=("$@")
CIPHERS=(speck simon speck64 simon64 present gift64)

echo "== build + C self-tests =="
make
make selftest

echo "== torch == C agreement =="
for c in "${CIPHERS[@]}"; do
  python3 train.py --cipher "$c" --device "$DEVICE" --self-test --reference "./$c"
done

echo "== train every cipher =="
CSVS=()
for c in "${CIPHERS[@]}"; do
  python3 train.py --cipher "$c" --device "$DEVICE" --out "results-$c" "${EXTRA[@]}"
  CSVS+=("results-$c/metrics.csv")
done

echo "== figure + table =="
python3 plot.py "${CSVS[@]}" --out accuracy.png
python3 summarize.py "${CSVS[@]}" --markdown comparison.md

echo
echo "[=^..^=] done: accuracy.png + comparison.md"
echo "controls (recommended, run per cipher):"
echo "  python3 train.py --cipher simon --device $DEVICE --features xor --out results-simon-xor"
echo "  python3 train.py --cipher simon --device $DEVICE --rounds 2 5 32 --shuffle-labels --out results-simon-shuf"
echo "  for s in 43 44; do python3 train.py --cipher simon --device $DEVICE --seed \$s --out results-simon-seed-\$s; done"
