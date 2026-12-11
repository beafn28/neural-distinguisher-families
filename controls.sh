#!/usr/bin/env bash
set -euo pipefail

CIPHER="${1:-simon}"
DEVICE="${2:-cpu}"
R="${ROUNDS:-2 5}"   # low rounds for the controls; override with ROUNDS="2 4 6"

echo "== control 1: equal information (--features xor) =="
python3 train.py --cipher "$CIPHER" --device "$DEVICE" --features xor \
  --rounds $R --out "ctrl-$CIPHER-xor"

echo "== control 2: shuffled labels (expect ~0.50) =="
python3 train.py --cipher "$CIPHER" --device "$DEVICE" --shuffle-labels \
  --rounds $R --out "ctrl-$CIPHER-shuffled"

echo "== control 3: seed spread (report variation across runs) =="
for s in 42 43 44; do
  python3 train.py --cipher "$CIPHER" --device "$DEVICE" --seed "$s" \
    --rounds $R --out "ctrl-$CIPHER-seed-$s"
done

echo
echo "[=^..^=] controls done for $CIPHER"
python3 summarize.py ctrl-$CIPHER-*/metrics.csv
