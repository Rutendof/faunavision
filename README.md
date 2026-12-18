<div align="center">

# FaunaVision

**Telling lookalike animal species apart, and showing *why* the model chose one over the other**

[Case study](https://rutendo-simango-portfolio.vercel.app/case-study/17) &nbsp;·&nbsp; No hosted demo yet: run it locally, see below

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-timm%20%C2%B7%20DINOv2-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![ONNX](https://img.shields.io/badge/Serving-ONNX%20Runtime%20%C2%B7%20FastAPI-005CED?style=flat-square)
![Status](https://img.shields.io/badge/Status-work%20in%20progress-E8772E?style=flat-square)

<img src="reports/img/cover.jpg" alt="Infrared camera-trap frame of a rhinoceros at night" width="560">

<sub>A night-time infrared camera-trap frame. Poor light, motion blur and partial animals are the normal case, not the exception.</sub>

</div>

## What it is

Camera traps in reserves capture thousands of photos. Rangers need to know quickly whether a frame holds a **rhino, a lion or an elephant**, and the hard part is that some species look almost the same (white vs black rhino, kudu vs nyala, spotted vs brown hyena).

FaunaVision is a pipeline built around that problem:

```mermaid
flowchart LR
    A[Camera-trap frame] --> B[MegaDetector<br/>drop empty frames]
    B --> C[Species classifier<br/>DINOv2 / distilled student]
    C --> D[Calibrated confidence]
    D --> E{Close call between<br/>two lookalikes?}
    E -- yes --> F[Flag for ranger review<br/>+ contrastive Grad-CAM]
    E -- no --> G[Report species]
```

| Idea | What it means |
|---|---|
| **Confusion clusters** | Species are grouped with their genuine lookalikes, so the benchmark tests fine-grained recognition rather than easy cases. |
| **Contrastive explanations** | "Why white rhino *and not* black rhino?", shown as a Grad-CAM heatmap on the difference between the two class scores. |
| **Honest uncertainty** | Calibrated confidence, and a review flag when the top two guesses are too close. |
| **Test on new places** | Pilanesberg, Kruger and Camdeboo are never seen in training, so results show how the model copes with a new reserve. |

## Results so far

> These come from a first **baseline** (frozen DINOv2 features and a linear classifier) run on a small local sample: 2,556 training images and 853 test images from the unseen reserves. The full dataset has 154,502 crops. The fine-tuned models are coded (steps 5 to 7 below) but their results are not in this repo yet.

| Baseline (linear head) | Validation (held-out cameras) | Test (unseen reserves) |
|---|---|---|
| Top-1 accuracy | 83.9% | **73.2%** |
| Top-5 accuracy | 96.1% | 91.1% |
| Macro-F1 | 81.7% | 72.0% |
| Calibration error (ECE) | 2.5% | 3.7% |

The drop from validation to test is the point of the design: a new reserve is harder than new cameras in a known one.

### Where the lookalike problem shows

| Pair (test set) | Right species | Images |
|---|---|---|
| White vs black rhinoceros | **55.2%** | 29 |
| Greater kudu vs nyala | 72.0% | 25 |
| Spotted vs brown hyena | 80.0% | 15 |
| Blue vs black wildebeest | 87.0% | 23 |
| Black-backed jackal vs Cape fox | 93.3% | 15 |
| Plains vs mountain zebra | 100% | 28 |
| Bontebok vs blesbok | 100% | 14 |
| Common duiker vs steenbok | 100% | 15 |

Easy pairs (zebras, bontebok vs blesbok, duiker vs steenbok) are solved. **White vs black rhino is close to a coin flip** at 55%, and that is exactly the pair that matters most for anti-poaching. Each pair has only 14 to 29 test images, so treat the percentages as indicative, not precise.

### Stage 1: removing empty frames

| Threshold | Empty removed | Animals kept | Priority species kept |
|---|---|---|---|
| 0.05 | 89.8% | 99.9% | 99.8% |
| **0.2** | **94.7%** | **99.9%** | **99.7%** |
| 0.5 | 98.5% | 99.5% | 98.7% |
| 0.7 | 99.3% | 98.1% | 95.2% |

Before any species model runs, MegaDetector filters out empty frames. At a threshold of 0.2 it removes **94.7%** of empty sequences while keeping **99.9%** of sequences with animals and **99.7%** of those with priority species (rhino, lion, elephant, cheetah and others). MegaDetector saw some Snapshot Safari data in training, so these numbers are probably optimistic.

## Stack

PyTorch and timm (DINOv2, ResNet-50, EfficientNet) · scikit-learn (linear probe, k-NN) · MegaDetector boxes · ONNX Runtime · FastAPI · Docker (Hugging Face Spaces ready) · iNaturalist API and LILA Snapshot Safari data

## Status and next steps

- Done: species selection, camera-trap dataset and splits, frozen baseline, detector triage, training and distillation scripts, contrastive Grad-CAM, ONNX export, inference API.
- Planned: a location and season prior (using where and when the photo was taken), not built yet.
- Next: run the full fine-tuning on Kaggle, report test results for each model, tune the lookalike-review margin, and publish a hosted demo.

## How to run it

<details>
<summary><b>Setup, data and training steps</b> (click to open)</summary>

```bash
python -m venv .venv
.venv\Scriptsctivate          # Windows
pip install -e ".[dev]"
pytest
```

Optional extras: `.[export]` (ONNX export) and `.[api]` (inference API). Training also needs PyTorch and timm, which Kaggle images already include.

#### Step 1: choose species

```bash
python scripts/select_species.py --place-id 113055 --min-observations 300
```

Queries the public iNaturalist API (throttled to about 1 request per second,
cached under `data/cache/`) and writes a proposal to `reports/species_selection/`.

#### Step 2: camera-trap dataset

Uses LILA's Snapshot Safari 2024 (CDLA-Permissive 1.0) from 12 Southern
African reserves, plus LILA's pre-computed MegaDetector boxes.

```bash
# metadata only (~120 MB download), into data/raw/lila/
python scripts/build_camtrap_index.py                          # ~6 min, streams 3 GB of JSON
python scripts/make_manifest.py --test-projects PLN,KRU,CDB    # splits + reports/data/coverage.md
python scripts/download_crops.py --limit 20                    # smoke test; full run on Kaggle
```

Test reserves (Pilanesberg, Kruger, Camdeboo) are never seen in training, so
results show how the model transfers to a new conservancy.

#### Step 3: frozen DINOv2 baseline (model 1)

Run `notebooks/01_kaggle_crops_and_dinov2_baseline.ipynb` on a free Kaggle
GPU. Locally, the same scripts run on a small sample:

```bash
python scripts/extract_features.py --crops data/crops_mini --manifest data/processed/manifest_mini.csv \
    --model vit_small_patch14_dinov2.lvd142m --out data/features_mini
python scripts/linear_probe.py --features data/features_mini --run smoke
```

Reports land in `reports/results/<run>/` with top-1/5, macro-F1, calibration,
per-class recall and lookalike-pair accuracy (e.g. white vs black rhino).

#### Step 4: detector triage

```bash
python scripts/triage_eval.py --projects PLN,KRU,CDB
```

Stage 1 of the pipeline: MegaDetector removes empty frames before any species
model runs. Scored per sequence (one trigger burst), because rangers review
events, not frames. For each confidence threshold it reports empty sequences
removed (work saved) and animal sequences kept, overall and for priority
species. MegaDetector saw some Snapshot Safari data in training, so treat
these numbers as optimistic.

#### Step 5: fine-tuned models (models 2 to 5)

On Kaggle, `notebooks/02_kaggle_models_distill_export.ipynb` runs steps 5 and 7
one stage per session (`kaggle kernels push -p kaggle/02_models`).

```bash
# Model 2: ResNet-50 baseline
python scripts/train.py --model resnet50.a1_in1k --run resnet50 --epochs 15
# Main model: DINOv2 ViT-B/14 with layer-wise LR decay
python scripts/train.py --model vit_base_patch14_dinov2.lvd142m --run dinov2_b14_ft --lr 5e-4 --layer-decay 0.7
# Model 5: refine the main model at 448 px for 2-3 epochs
python scripts/train.py --model vit_base_patch14_dinov2.lvd142m --run dinov2_b14_448     --img-size 448 --epochs 3 --init checkpoints/dinov2_b14_ft/best.pt
```

AdamW with warmup and cosine decay, label smoothing, RandAugment,
class-balanced sampling (inverse square-root frequency) and weight EMA. A
checkpoint is written every epoch, and `--resume` continues an interrupted
Kaggle session. The best epoch by validation macro-F1 is calibrated
(temperature fitted on validation) and scored on the unseen test reserves.
Results go to `reports/results/<run>/`, including `val_logits.npz` and
`test_logits.npz`.

#### Step 6: contrastive explanations

`faunavision.explain.contrastive_gradcam(model, x, class_a, class_b)` targets
`logit[A] - logit[B]`, so the heatmap shows what favours white rhino **over**
black rhino rather than just where the rhino is. It works for CNNs and ViTs.
`overlay(image, cam)` draws the map on the crop. The maps are diagnostic aids,
not proof that the model reasons like an expert.

#### Step 7: distilled student and ONNX export (model 6)

```bash
# Distil model 5 into a small student (the teacher scores each augmented batch)
python scripts/train.py --model efficientnet_b0.ra_in1k --run student_b0     --teacher checkpoints/dinov2_b14_448/best.pt --kd-alpha 0.7 --kd-temp 2
# Export to a single .onnx file and check it against PyTorch
python scripts/export_onnx.py --ckpt checkpoints/student_b0/best.pt --out exports/model.onnx     --metrics reports/results/student_b0/metrics.json
```

The export writes `model.json` next to the `.onnx`, holding the class list,
input size, normalisation, calibration temperature and the lookalike-review
margin. That margin is tuned on validation logits as the smallest gap between
the top two predictions that flags `--review-recall` (default 0.8) of
lookalike errors. The script prints the recall it reaches and the share of
crops it sends to review: the ranger workload that recall costs. Errors whose
runner-up is outside the cluster can never be flagged, so the target may be
out of reach for some models.

#### Step 8: inference API

```bash
pip install -e ".[api]"
FAUNAVISION_MODEL=exports/model.onnx uvicorn faunavision.api:app --app-dir src
```

ONNX Runtime on CPU, with no PyTorch needed at serving time.

- `GET /health`: loaded model, input size and class count.
- `POST /predict` (multipart `file`, optional `top_k`): one animal crop in,
  top-k species out with common name, probability, cluster and priority, plus
  `priority_alert` and `lookalike_review` flags for triage.

Uploads are capped at 10 MB, limited to JPEG, PNG or WebP, and checked
against decompression bombs.

### Docker / Hugging Face Spaces

```bash
docker build -t faunavision-api .        # needs exports/model.onnx and exports/model.json
docker run --rm -p 7860:7860 faunavision-api
```

The image holds only the API code and the model, with no PyTorch and no
training data (`.dockerignore` whitelists what goes in). It follows the
Spaces conventions: port 7860 and uid 1000. To deploy, push the Dockerfile,
`pyproject.toml`, `src/` and the model (via Git LFS) to a Docker Space whose
README front matter has `sdk: docker` and `app_port: 7860`.

</details>

## Data and licensing

Only research-grade iNaturalist observations with Creative Commons licences and the CDLA-Permissive Snapshot Safari camera-trap data are used. Full training images are downloaded locally and are **not** redistributed here; the few sample crops shown above come from the permissively licensed camera-trap set.
