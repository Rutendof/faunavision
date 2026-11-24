"""Assemble a Hugging Face Space (Docker SDK) folder from this repo, ready to push.

A Space is its own git repository, separate from this one, so this script
copies only what the Space needs into --out (default: build/hf-space/,
gitignored) rather than publishing anything itself.

Usage:
    # structure only, no model yet
    python scripts/prepare_hf_space.py

    # once the student is exported (scripts/export_onnx.py)
    python scripts/prepare_hf_space.py --model exports/model.onnx --meta exports/model.json

Then, to actually deploy (not run by this script):
    cd build/hf-space
    git init -q && git lfs install && git lfs track "*.onnx"
    git remote add space https://huggingface.co/spaces/<user>/<space-name>
    git add -A && git commit -m "Deploy FaunaVision" && git push space main
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SPACE_README = """---
title: FaunaVision
emoji: \U0001F98F
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
---

# FaunaVision

Lookalike-aware species classification for Southern African camera-trap crops.
ONNX Runtime on CPU; see the main repo for training and evaluation:
https://github.com/Rutendof/faunavision

- `GET /health`: loaded model, input size, class count.
- `POST /predict` (multipart `file`, optional `top_k`): top-k species with
  common name, probability, lookalike cluster and priority, plus
  `priority_alert` and `lookalike_review` flags for ranger triage.
"""

GITATTRIBUTES = "*.onnx filter=lfs diff=lfs merge=lfs -text\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=ROOT / "build" / "hf-space")
    p.add_argument("--model", type=Path, default=None, help="exported .onnx (scripts/export_onnx.py --out)")
    p.add_argument("--meta", type=Path, default=None, help="its .json sidecar; defaults to --model with .json")
    args = p.parse_args()

    out = args.out
    if out.exists():
        shutil.rmtree(out)  # rebuilt fresh each time, so stale files never linger
    out.mkdir(parents=True)

    shutil.copy2(ROOT / "Dockerfile", out / "Dockerfile")
    shutil.copy2(ROOT / ".dockerignore", out / ".dockerignore")
    shutil.copy2(ROOT / "pyproject.toml", out / "pyproject.toml")
    shutil.copytree(ROOT / "src", out / "src",
                    ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    (out / "README.md").write_text(SPACE_README, encoding="utf-8")
    (out / ".gitattributes").write_text(GITATTRIBUTES, encoding="utf-8")

    model = args.model
    if model:
        meta = args.meta or model.with_suffix(".json")
        if not model.exists() or not meta.exists():
            sys.exit(f"missing {model} or {meta}; export the model first with scripts/export_onnx.py")
        (out / "exports").mkdir()
        shutil.copy2(model, out / "exports" / "model.onnx")
        shutil.copy2(meta, out / "exports" / "model.json")
        print(f"copied model: {model} ({model.stat().st_size / 2**20:.1f} MB)")
    else:
        print("no --model given: structure only, Docker build will fail until exports/model.{onnx,json} exist")

    print(f"Space folder ready at {out}")
    print("next: cd into it, git init, git lfs track \"*.onnx\", add your Space remote, commit and push "
          "(see this script's docstring) -- ask before pushing, since that deploys to your HF account")


if __name__ == "__main__":
    main()
