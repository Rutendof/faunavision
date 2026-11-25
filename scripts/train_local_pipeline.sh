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
#
# A clean (uncontended) 1-epoch benchmark of resnet50 on the FULL 150k-row train split took
# 10,294s (~2.9h) on this GPU -- full multi-epoch runs across all 4 stages would take days, not
# a day. --max-per-class caps the *training* split per class (val/test stay full-size, so
# reported metrics are still honest) to keep epochs tractable; it's heavier at 224px (300/class,
# ~15.5k rows) and capped harder at 448px (150/class) since attention cost scales much faster
# than image-side length there. Epoch counts are deliberately conservative; raise them (or just
# re-run the same stage -- everything resumes) if there's time budget left.
set -euo pipefail
cd "$(dirname "$0")/.."

CROPS="${1:-data/crops}"
MANIFEST="${2:-data/processed/manifest.csv}"
MAIN_MODEL="vit_small_patch14_dinov2.lvd142m"
WORKERS="${WORKERS:-6}"
PY="$(dirname "$0")/../.venv/Scripts/python.exe"

run() { echo "=== $* ==="; "$@"; }

run "$PY" scripts/train.py --model resnet50.a1_in1k --run resnet50 \
    --manifest "$MANIFEST" --crops "$CROPS" --epochs 8 --batch-size 16 --workers "$WORKERS" \
    --max-per-class 300 --resume

run "$PY" scripts/train.py --model "$MAIN_MODEL" --run dinov2_s14_ft \
    --manifest "$MANIFEST" --crops "$CROPS" --epochs 6 --lr 5e-4 --layer-decay 0.7 \
    --batch-size 24 --workers "$WORKERS" --max-per-class 300 --resume

run "$PY" scripts/train.py --model "$MAIN_MODEL" --run dinov2_s14_448 \
    --manifest "$MANIFEST" --crops "$CROPS" --img-size 448 --epochs 2 --lr 1e-4 \
    --layer-decay 0.7 --warmup-epochs 0.2 --batch-size 6 --workers "$WORKERS" \
    --max-per-class 150 --init checkpoints/dinov2_s14_ft/best.pt --resume

run "$PY" scripts/train.py --model efficientnet_b0.ra_in1k --run student_b0 \
    --manifest "$MANIFEST" --crops "$CROPS" --teacher checkpoints/dinov2_s14_448/best.pt \
    --kd-alpha 0.7 --kd-temp 2 --epochs 6 --batch-size 24 --workers "$WORKERS" \
    --max-per-class 150 --resume

run "$PY" scripts/export_onnx.py --ckpt checkpoints/student_b0/best.pt \
    --out exports/model.onnx --metrics reports/results/student_b0/metrics.json

echo "=== done: exports/model.onnx + exports/model.json ==="
