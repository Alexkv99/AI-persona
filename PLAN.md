# AI Persona Pipeline — Implementation Plan

## Hardware Profile
- **GPU**: NVIDIA RTX 5060, 16GB VRAM
- **Use case**: Personal / Research (non-commercial licenses OK)
- **Strategy**: Benchmark-first — test zero-shot consistency models before committing to LoRA training

---

## Phase 0: Environment Setup

### 0.1 — Core Stack
- Python 3.10+ virtual environment (venv)
- PyTorch with CUDA support (auto-detect RTX 5060 / CUDA 12.x)
- Git + Git LFS
- ComfyUI (clone from https://github.com/comfyanonymous/ComfyUI)
- ComfyUI Manager (for extension management)
- Verify: GPU detection, VRAM reporting, PyTorch CUDA status

### 0.2 — Base Models (16GB-Compatible)
**Checkpoints** (`ComfyUI/models/checkpoints/`):
- RealVisXL v5.0 (SDXL-based, photorealistic, ~6.5GB)
- Juggernaut XL v9 (SDXL-based, photorealistic)

**Flux Models** (`ComfyUI/models/unet/` or `diffusion_models/`):
- Flux.1-dev GGUF Q5_K_S (~8GB, fits 16GB VRAM)
- Flux.1 Kontext dev (FP8 quantized, ~12GB VRAM usage)

**VAE** (`ComfyUI/models/vae/`):
- SDXL VAE (sdxl_vae.safetensors)
- Flux VAE (ae.safetensors)

**Upscalers** (`ComfyUI/models/upscale_models/`):
- 4x-UltraSharp
- RealESRGAN_x4plus

**Text Encoders** (for Flux):
- CLIP-L and T5-XXL (FP8 quantized to fit in VRAM)

### 0.3 — ComfyUI Extensions
Install these custom nodes:
1. ComfyUI-Impact-Pack (FaceDetailer)
2. ComfyUI_IPAdapter_plus (IP-Adapter for character ref)
3. ComfyUI-AnimateDiff-Evolved (GIF/animation)
4. comfyui_controlnet_aux (ControlNet preprocessors)
5. ComfyUI Advanced ControlNet
6. ComfyUI-VideoHelperSuite (GIF/video export)
7. ComfyUI_FizzNodes (animation scheduling)
8. ComfyUI-LivePortraitKJ (facial animation)
9. ComfyUI-GGUF (for running quantized Flux models on 16GB)
10. ComfyUI-PuLID-Flux (PuLID character consistency)
11. ComfyUI_InfiniteYou (ByteDance, official node)
12. ComfyUI_StoryDiffusion (unified hub for many consistency models)

**ControlNet Models** (`ComfyUI/models/controlnet/`):
- control-lora-openposeXL
- control-lora-cannyXL

---

## Phase 1: Benchmark Framework

### 1.1 — Standard Test Protocol
Create a reproducible benchmark that evaluates each model on the SAME criteria:

**Test Inputs:**
- 1 "base" reference face image (generated or sourced)
- A set of 10 standardized prompts covering:
  - 3 outfit changes (casual, formal, athletic)
  - 3 pose variations (front, 3/4 view, profile)
  - 2 lighting conditions (daylight, golden hour)
  - 2 settings (indoor studio, outdoor park)

**Evaluation Criteria (per model):**
1. **Face Identity Similarity** — cosine similarity of face embeddings (InsightFace) between reference and outputs
2. **Image Quality** — FID-like perceptual quality score + face quality (sharpness, symmetry)
3. **Prompt Adherence** — does the output actually match the outfit/pose/setting described?
4. **VRAM Usage** — peak VRAM during inference
5. **Speed** — seconds per image
6. **Consistency Across Batch** — similarity variance across all 10 outputs (lower = more consistent)

### 1.2 — Evaluation Script (`scripts/benchmark.py`)
Python script that:
- Runs each model's workflow via ComfyUI API
- Collects outputs and computes face embedding similarity (InsightFace/ArcFace)
- Measures VRAM and timing
- Generates an HTML report with side-by-side comparisons
- Outputs a CSV scorecard

---

## Phase 2: Zero-Shot Model Testing

Models to benchmark, prioritized by 16GB VRAM compatibility:

### Tier 1 — Best Fit for 16GB VRAM

| Model | Base | VRAM Est. | Why Test |
|-------|------|-----------|----------|
| **PuLID Flux II** | Flux.1-dev GGUF | ~12-14GB | Community standard for face consistency in Flux, actively maintained |
| **Flux.1 Kontext dev** | Flux Kontext (12B) | ~12-16GB (FP8) | Native character consistency + editing, official BFL model |
| **PhotoMaker V2** | SDXL | ~8-10GB | Lightweight, fast, good for SDXL pipeline |
| **ConsistentID** | SDXL | ~8-10GB | Fine-grained facial identity, single reference image |
| **DreamO v1.1** | Flux.1-dev | ~12-14GB | Unified ID + garment + style, Turbo LoRA (12 steps) |

### Tier 2 — Might Fit (Need Testing)

| Model | Base | VRAM Est. | Why Test |
|-------|------|-----------|----------|
| **InfiniteYou** | Flux.1-dev | ~24GB FP8 (may fit with GGUF) | ICCV 2025 highlight, strong ID preservation |
| **UNO** | Flux.1-dev | ~14-18GB | Multi-subject consistency, ICCV 2025 |
| **InstantCharacter** | Hunyuan DiT | ~14-16GB | 10M training samples, one-image input |

### Tier 3 — Out of Reach (Reference Only)

| Model | Why Skip |
|-------|----------|
| **FLUX.2 [dev]** (32B) | Needs ~20GB+ even quantized — monitor for future GGUF releases |

### Per-Model Workflow
For each model, create a ComfyUI workflow JSON that:
1. Loads the appropriate base model + consistency adapter
2. Takes a single reference face image as input
3. Generates 10 test images using the standard prompts
4. Applies FaceDetailer post-processing
5. Saves outputs to `./output/benchmark/[model_name]/`

---

## Phase 3: Character Design & Selection

### 3.1 — Generate Reference Character
Using the **best-scoring model from Phase 2**, generate a base character:
- Resolution: 1024x1024
- Photo-quality female character with defined features
- Generate 20+ variations, curate down to 3-5 "hero" reference images
- These become the canonical reference for all future generation

### 3.2 — Character Curation Script (`scripts/curate_character.py`)
- Face detection + quality scoring (InsightFace / MediaPipe)
- Embedding clustering to find the tightest identity cluster
- Auto-caption with BLIP-2 or WD-tagger
- Output: curated reference set in `./reference_images/`

### 3.3 — Character Consistency Sheet
Generate a grid of the character in various outfits, poses, angles, expressions to validate consistency before production.

---

## Phase 4: LoRA Training (Optional Enhancement)

**Only proceed if zero-shot models don't meet quality bar.**

### 4.1 — Training Setup
- Kohya_ss (sd-scripts) for SDXL LoRA, or ai-toolkit for Flux LoRA
- Training data: curated reference images from Phase 3
- Config: rank 32, alpha 16, lr 1e-4, cosine scheduler, 15-20 epochs
- Trigger word: `ohgirl` (or chosen identifier)

### 4.2 — LoRA Test Suite
- Character sheet generation at multiple LoRA weights (0.5-1.0)
- Compare LoRA results against best zero-shot model
- Pick approach that wins on consistency + quality

### 4.3 — Hybrid Approach
If LoRA wins on identity but zero-shot wins on flexibility:
- Use LoRA for static images (maximum consistency)
- Use zero-shot (PuLID/Kontext) for quick variations and animation inputs
- Combine: LoRA base + PuLID face lock for maximum fidelity

---

## Phase 5: Production Workflows

### 5.1 — Pose-Controlled Shoots (`workflows/posed_shoot.json`)
- Base model + character adapter (LoRA or zero-shot, whichever won)
- ControlNet OpenPose for pose control
- Outfit/background prompt inputs
- FaceDetailer + upscaling pipeline
- Output: `./output/shoots/[date]/`

### 5.2 — Batch Generation (`scripts/batch_generate.py`)
- Read scene definitions from `scenes.csv`
- Call ComfyUI API for each scene (3 variations each)
- Auto face-check, upscale, organize
- Generate HTML gallery preview

### 5.3 — Sample Scene Library
Pre-built `scenes.csv` with 10+ scenes:
- Beach sunset / white sundress / tropical background
- Coffee shop / casual sweater / cozy cafe
- City night / leather jacket / urban street
- Gym / athletic wear / modern gym
- Home cozy / oversized hoodie / fairy lights
- etc.

---

## Phase 6: Animation & GIFs

### 6.1 — AnimateDiff Workflow (`workflows/animate_character.json`)
- Base model + character adapter + AnimateDiff motion module
- Still image input → 16-24 frame animation loop
- Motion types: subtle movement, head turn, hair blowing
- Export: GIF (optimized, looping) + MP4 (H.264)

### 6.2 — LivePortrait Facial Animation (`workflows/face_animate.json`)
- Front-facing character image → animated expressions
- Smile, wink, head tilt, looking around
- Driving video collection in `./assets/driving_videos/`

---

## Phase 7: Post-Processing & Publishing

### 7.1 — Batch Post-Processing (`scripts/post_process.py`)
- Face quality check (reject distorted)
- Auto color correction (white balance, exposure)
- Optional film grain for realism
- Background blur (portrait DoF effect)
- Resize to platform dimensions: 1080x1080, 1080x1350, 1080x1920
- Strip EXIF metadata
- Output: `./output/ready/[format]/`

### 7.2 — Content Calendar (`scripts/content_planner.py`)
- Generate weekly/monthly content plans
- Scene/outfit/mood suggestions with variety tracking
- Output: Markdown + CSV + JSON

---

## Project Directory Structure

```
AI-persona/
├── ComfyUI/                          # Generation engine (cloned)
│   ├── models/
│   │   ├── checkpoints/              # SDXL models (RealVisXL, Juggernaut)
│   │   ├── diffusion_models/         # Flux models (GGUF, Kontext)
│   │   ├── lora/                     # Trained LoRA (Phase 4)
│   │   ├── controlnet/               # Pose & edge control
│   │   ├── ipadapter/                # IP-Adapter models
│   │   ├── pulid/                    # PuLID models
│   │   ├── upscale_models/           # Upscalers
│   │   ├── vae/                      # VAE models
│   │   └── animatediff/              # Motion modules
│   └── custom_nodes/                 # Extensions
├── workflows/                        # ComfyUI workflow JSONs
│   ├── benchmark/                    # One workflow per model
│   │   ├── pulid_flux_test.json
│   │   ├── kontext_test.json
│   │   ├── photomaker_test.json
│   │   ├── consistentid_test.json
│   │   └── dreamo_test.json
│   ├── character_base.json
│   ├── character_sheet.json
│   ├── posed_shoot.json
│   ├── animate_character.json
│   └── face_animate.json
├── scripts/
│   ├── benchmark.py                  # Model comparison evaluator
│   ├── curate_character.py           # Image curation + quality scoring
│   ├── batch_generate.py             # Scene-based batch production
│   ├── post_process.py               # Post-processing pipeline
│   └── content_planner.py            # Content calendar generator
├── reference_images/                 # Canonical character references
├── training_data/                    # Curated images for LoRA (Phase 4)
├── assets/
│   ├── pose_references/              # Pose reference images
│   └── driving_videos/              # Animation driving videos
├── output/
│   ├── benchmark/                    # Model comparison outputs
│   ├── character_base/               # Initial generation
│   ├── character_sheet/              # Consistency validation
│   ├── shoots/                       # Production images
│   ├── animations/                   # GIFs and videos
│   └── ready/                        # Post-processed, publish-ready
├── plans/                            # Content calendars
├── scenes.csv                        # Scene definitions
├── requirements.txt                  # Python dependencies
├── PLAN.md                           # This file
└── README.md                         # Project documentation
```

---

## Implementation Order

| Step | Phase | What | Depends On |
|------|-------|------|------------|
| 1 | 0.1 | Install Python, PyTorch, ComfyUI | Nothing |
| 2 | 0.2 | Download base models (SDXL + Flux GGUF) | Step 1 |
| 3 | 0.3 | Install ComfyUI extensions | Step 1 |
| 4 | 1.1 | Define benchmark protocol + test prompts | Step 2, 3 |
| 5 | 1.2 | Write benchmark evaluation script | Step 4 |
| 6 | 2 | Create per-model workflows + run benchmarks | Step 5 |
| 7 | 3.1 | Generate base character with winning model | Step 6 |
| 8 | 3.2 | Curate character reference set | Step 7 |
| 9 | 3.3 | Validate with character sheet | Step 8 |
| 10 | 4 | (Optional) Train LoRA if zero-shot insufficient | Step 8 |
| 11 | 5 | Build production workflows | Step 9 or 10 |
| 12 | 6 | Animation workflows | Step 11 |
| 13 | 7 | Post-processing + content planning scripts | Step 11 |

---

## Key Decision Points

1. **After Phase 2**: Which model wins the benchmark? This determines the entire downstream pipeline.
2. **After Phase 3**: Is zero-shot consistency good enough, or do we need LoRA?
3. **After Phase 4** (if needed): LoRA vs zero-shot vs hybrid — which approach for production?

---

## 16GB VRAM Optimization Notes

- Use GGUF quantized Flux models (Q5_K_S or Q4_K_S) to fit within 16GB
- Enable `--lowvram` or `--gpu-only` flags in ComfyUI as needed
- For Flux Kontext: use FP8 transformer + FP16 VAE
- Run upscaling as a separate pass (don't keep base model in VRAM during upscale)
- Close other GPU-using applications during generation
- AnimateDiff may require lower resolution (768x768) or fewer frames on 16GB
