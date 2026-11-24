#!/usr/bin/env bash
# Run models 2-6 + ONNX export end to end on a local GPU, as an alternative to Kaggle
# (e.g. when Kaggle's internet access isn't available -- see notebook 01's failure mode).
#
# On a small/entry GPU (<=4 GB), vit_base_patch14_dinov2 (the roadmap's planned "main
# model") pins near 100% VRAM from weights + EMA + AdamW state alone, regardless of batch
# size, which is too risky for an unattended multi-hour run. This pipeline substitutes
# vit_small_patch14_dinov2 for that role; swap MAIN_MODEL below if your GPU has more headroom.
#
# Usage: scripts/train_local_pipeline.sh [crops_dir] [manifest_csv]
# Epoch counts are deliberately conservative for a weak/entry GPU; raise them (or just
# re-run the same stage -- everything resumes) if there's time budget left.
set -euo pipefail
cd "$(dirname "$0")/.."

CROPS="${1:-data/crops}"
MANIFEST="${2:-data/processed/manifest.csv}"
MAIN_MODEL="vit_small_patch14_dinov2.lvd142m"
WORKERS="${WORKERS:-6}"

run() { echo "=== $* ==="; "$@"; }

run python scripts/train.py --model resnet50.a1_in1k --run resnet50 \
    --manifest "$MANIFEST" --crops "$CROPS" --epochs 8 --batch-size 16 --workers "$WORKERS" --resume

run python scripts/train.py --model "$MAIN_MODEL" --run dinov2_s14_ft \
    --manifest "$MANIFEST" --crops "$CROPS" --epochs 6 --lr 5e-4 --layer-decay 0.7 \
    --batch-size 24 --workers "$WORKERS" --resume

run python scripts/train.py --model "$MAIN_MODEL" --run dinov2_s14_448 \
    --manifest "$MANIFEST" --crops "$CROPS" --img-size 448 --epochs 2 --lr 1e-4 \
    --layer-decay 0.7 --warmup-epochs 0.2 --batch-size 6 --workers "$WORKERS" \
    --init checkpoints/dinov2_s14_ft/best.pt --resume

run python scripts/train.py --model efficientnet_b0.ra_in1k --run student_b0 \
    --manifest "$MANIFEST" --crops "$CROPS" --teacher checkpoints/dinov2_s14_448/best.pt \
    --kd-alpha 0.7 --kd-temp 2 --epochs 10 --batch-size 24 --workers "$WORKERS" --resume

run python scripts/export_onnx.py --ckpt checkpoints/student_b0/best.pt \
    --out exports/model.onnx --metrics reports/results/student_b0/metrics.json

echo "=== done: exports/model.onnx + exports/model.json ==="
