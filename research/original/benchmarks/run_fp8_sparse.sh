#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/GPU-Unlock-Lab"

TARGET="$(cat /sys/module/gpu_unlock/parameters/targets)"

case "$TARGET" in
    "(null)"|"") MODE=stock ;;
    0000:01:00.0) MODE=unlocked ;;
    *) echo "STOP: Unknown mode"; exit 1 ;;
esac

powerprofilesctl set balanced
sudo systemctl stop nvidia-powerd

BAT="$(cat /sys/class/power_supply/BAT1/capacity)"
AC="$(cat /sys/class/power_supply/ACAD/online)"

if [[ "$BAT" -lt 60 ]]; then
    echo "STOP: Battery $BAT% — Minimum required 60%"
    exit 1
fi

if [[ "$AC" != 1 ]]; then
    echo "STOP: AC adapter disconnected"
    exit 1
fi

echo "BATTERY & AC GATE: PASS"

LIMIT="$(nvidia-smi \
    --query-gpu=enforced.power.limit \
    --format=csv,noheader,nounits)"

awk -v x="$LIMIT" \
    'BEGIN {exit !(x >= 79.9 && x <= 80.1)}'

sha256sum -c benchmarks/native/fp8_sparse.sha256

DIR="reports/fp8-sparse-$MODE-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$DIR"

sudo journalctl -k -b --no-pager > "$DIR/kernel.log"

if [[ "$MODE" == unlocked ]]; then
    grep -q 'gpu_unlock: unlocked' "$DIR/kernel.log"
else
    if grep -q 'gpu_unlock: unlocked' "$DIR/kernel.log"; then
        echo "STOP: Unexpected unlock"
        exit 1
    fi
fi

echo "Mode: $MODE"
echo "Power: $LIMIT W"
echo "Battery: $BAT%"

PID=""

cleanup() {
    if [[ -n "$PID" ]]; then
        kill "$PID" 2>/dev/null || true
        wait "$PID" 2>/dev/null || true
        PID=""
    fi
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for ROUND in 1; do

    if [[ "$ROUND" == 2 ]]; then
        ORDER="E4-E4-DENSE E4-E4-SPARSE E4-E5-DENSE E4-E5-SPARSE E5-E4-DENSE E5-E4-SPARSE E5-E5-DENSE E5-E5-SPARSE"
    else
        ORDER="E4-E4-DENSE E4-E4-SPARSE E4-E5-DENSE E4-E5-SPARSE E5-E4-DENSE E5-E4-SPARSE E5-E5-DENSE E5-E5-SPARSE"
    fi

    for OP in $ORDER; do

        NAME="$OP-r$ROUND"

        echo "===== $NAME ====="

        nvidia-smi \
            --query-gpu=timestamp,temperature.gpu,power.draw,enforced.power.limit,clocks.sm,clocks.mem,utilization.gpu \
            --format=csv -lms 100 \
            > "$DIR/$NAME.csv" &

        PID=$!

        sleep 1
        kill -0 "$PID"

        benchmarks/native/fp8_sparse "$OP" \
            2>&1 | tee "$DIR/$NAME.txt"

        cleanup

        sleep 30

    done
done

echo "===== RESULTS ====="

grep '^RESULT ' "$DIR"/*.txt

echo "===== GPU ERRORS ====="

sudo journalctl -k -b --no-pager \
    | grep -Ei 'NVRM: Xid|GPU has fallen off|hardware error' \
    || true

echo "Reports: $DIR"

