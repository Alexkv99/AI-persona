# AI Persona Pipeline

A local workflow for creating and maintaining a consistent AI-generated persona using open-source image generation models. The pipeline benchmarks multiple zero-shot character consistency models, then builds production workflows around the best performer.

## Hardware Requirements

- **GPU**: NVIDIA RTX 5060 16GB VRAM (or equivalent)
- **RAM**: 32GB+ recommended
- **Disk**: ~50GB for models, training data, and outputs
- **OS**: Linux (tested), Windows (should work with ComfyUI)

## Quick Start

```bash
# 1. Set up the environment
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 2. Run the setup script (installs ComfyUI, models, extensions)
python scripts/setup_environment.py

# 3. Start ComfyUI
cd ComfyUI && python main.py --listen 0.0.0.0 --port 8188

# 4. Run the benchmark to find the best consistency model
python scripts/benchmark.py --output ./output/benchmark/

# 5. Generate your character with the winning model
# (Load the appropriate workflow in ComfyUI at http://localhost:8188)
```

## Pipeline Overview

### Phase 0: Environment Setup
Install ComfyUI, base models (SDXL + Flux GGUF), and 12 custom nodes for character consistency, animation, and post-processing.

### Phase 1-2: Benchmark Zero-Shot Models
Test 5+ open-source consistency models head-to-head:
- **PuLID Flux II** — Face consistency via identity injection
- **Flux.1 Kontext dev** — Native character consistency + editing
- **PhotoMaker V2** — Lightweight SDXL-based ID preservation
- **ConsistentID** — Fine-grained facial identity
- **DreamO v1.1** — Unified ID + garment + style

Each model generates 10 images from the same reference face. Evaluation metrics: face embedding similarity (InsightFace), image quality, VRAM usage, speed.

### Phase 3: Character Design
Generate and curate a base character using the winning model. Select 3-5 canonical reference images via face embedding clustering.

### Phase 4: LoRA Training (Optional)
Only if zero-shot consistency is insufficient. Train SDXL or Flux LoRA using Kohya_ss / ai-toolkit.

### Phase 5: Production Workflows
Pose-controlled image generation with ControlNet, batch scene generation from CSV definitions.

### Phase 6: Animation
AnimateDiff for motion loops, LivePortrait for facial expression animation.

### Phase 7: Post-Processing
Auto color correction, background blur, platform-specific resizing, EXIF stripping.

## Project Structure

```
AI-persona/
├── workflows/              # ComfyUI workflow JSONs
│   ├── benchmark/          # Per-model benchmark workflows
│   ├── character_base.json
│   ├── character_sheet.json
│   ├── posed_shoot.json
│   ├── animate_character.json
│   └── face_animate.json
├── scripts/
│   ├── setup_environment.py
│   ├── benchmark.py
│   ├── curate_character.py
│   ├── batch_generate.py
│   ├── post_process.py
│   └── content_planner.py
├── reference_images/       # Canonical character references
├── assets/                 # Pose refs, driving videos
├── output/                 # All generated content
├── scenes.csv              # Scene definitions for batch gen
├── benchmark_prompts.json  # Standardized test prompts
├── requirements.txt
├── PLAN.md
└── README.md
```

## Models Used

| Model | Type | Size | License |
|-------|------|------|---------|
| RealVisXL v5.0 | SDXL Checkpoint | ~6.5GB | Open |
| Flux.1-dev GGUF | Flux Base (quantized) | ~8GB | Non-commercial |
| Flux.1 Kontext dev | Flux Editing | ~12GB | Non-commercial |
| PuLID Flux II | Face Adapter | ~1GB | Open |
| PhotoMaker V2 | ID Adapter | ~1GB | Open |
| ConsistentID | ID Adapter | ~1GB | Open |
| DreamO v1.1 | Unified Adapter | ~2GB | Open |

## 16GB VRAM Tips

- Use GGUF quantized Flux models (Q5_K_S or Q4_K_S)
- Run upscaling as a separate pass
- For AnimateDiff: use 768x768 or fewer frames
- Close other GPU applications during generation
- Use `--lowvram` flag in ComfyUI if needed
