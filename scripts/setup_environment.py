#!/usr/bin/env python3
"""
AI Persona Pipeline — Environment Setup Script

Sets up ComfyUI, downloads base models, and installs all required extensions.
Designed for NVIDIA RTX 5060 (16GB VRAM).

Usage:
    python scripts/setup_environment.py [--skip-models] [--skip-extensions] [--comfyui-dir ./ComfyUI]
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────

COMFYUI_REPO = "https://github.com/comfyanonymous/ComfyUI.git"
COMFYUI_MANAGER_REPO = "https://github.com/ltdrdata/ComfyUI-Manager.git"

CUSTOM_NODES = {
    "ComfyUI-Impact-Pack": "https://github.com/ltdrdata/ComfyUI-Impact-Pack.git",
    "ComfyUI_IPAdapter_plus": "https://github.com/cubiq/ComfyUI_IPAdapter_plus.git",
    "ComfyUI-AnimateDiff-Evolved": "https://github.com/Kosinkadink/ComfyUI-AnimateDiff-Evolved.git",
    "comfyui_controlnet_aux": "https://github.com/Fannovel16/comfyui_controlnet_aux.git",
    "ComfyUI-Advanced-ControlNet": "https://github.com/Kosinkadink/ComfyUI-Advanced-ControlNet.git",
    "ComfyUI-VideoHelperSuite": "https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git",
    "ComfyUI_FizzNodes": "https://github.com/FizzleDorf/ComfyUI_FizzNodes.git",
    "ComfyUI-LivePortraitKJ": "https://github.com/kijai/ComfyUI-LivePortraitKJ.git",
    "ComfyUI-GGUF": "https://github.com/city96/ComfyUI-GGUF.git",
    "ComfyUI-PuLID-Flux": "https://github.com/balazik/ComfyUI-PuLID-Flux.git",
    "ComfyUI_InfiniteYou": "https://github.com/bytedance/ComfyUI_InfiniteYou.git",
    "ComfyUI_StoryDiffusion": "https://github.com/smthemex/ComfyUI_StoryDiffusion.git",
}

# Model download URLs (HuggingFace / CivitAI)
# These are placeholders — actual download requires huggingface-cli or wget
MODELS = {
    "checkpoints": [
        {
            "name": "RealVisXL v5.0",
            "filename": "RealVisXL_V5.0.safetensors",
            "source": "huggingface",
            "repo": "SG161222/RealVisXL_V5.0",
            "file": "RealVisXL_V5.0.safetensors",
        },
    ],
    "diffusion_models": [
        {
            "name": "Flux.1-dev GGUF Q5_K_S",
            "filename": "flux1-dev-Q5_K_S.gguf",
            "source": "huggingface",
            "repo": "city96/FLUX.1-dev-gguf",
            "file": "flux1-dev-Q5_K_S.gguf",
        },
        {
            "name": "Flux.1 Kontext dev",
            "filename": "flux1-kontext-dev.safetensors",
            "source": "huggingface",
            "repo": "black-forest-labs/FLUX.1-Kontext-dev",
            "file": "flux1-kontext-dev.safetensors",
        },
    ],
    "vae": [
        {
            "name": "SDXL VAE",
            "filename": "sdxl_vae.safetensors",
            "source": "huggingface",
            "repo": "stabilityai/sdxl-vae",
            "file": "sdxl_vae.safetensors",
        },
        {
            "name": "Flux VAE",
            "filename": "ae.safetensors",
            "source": "huggingface",
            "repo": "black-forest-labs/FLUX.1-dev",
            "file": "ae.safetensors",
        },
    ],
    "clip": [
        {
            "name": "CLIP-L",
            "filename": "clip_l.safetensors",
            "source": "huggingface",
            "repo": "comfyanonymous/flux_text_encoders",
            "file": "clip_l.safetensors",
        },
        {
            "name": "T5-XXL FP8",
            "filename": "t5xxl_fp8_e4m3fn.safetensors",
            "source": "huggingface",
            "repo": "comfyanonymous/flux_text_encoders",
            "file": "t5xxl_fp8_e4m3fn.safetensors",
        },
    ],
    "upscale_models": [
        {
            "name": "4x-UltraSharp",
            "filename": "4x-UltraSharp.pth",
            "source": "url",
            "url": "https://huggingface.co/uwg/upscaler/resolve/main/ESRGAN/4x-UltraSharp.pth",
        },
        {
            "name": "RealESRGAN_x4plus",
            "filename": "RealESRGAN_x4plus.pth",
            "source": "url",
            "url": "https://huggingface.co/uwg/upscaler/resolve/main/ESRGAN/RealESRGAN_x4plus.pth",
        },
    ],
    "controlnet": [
        {
            "name": "OpenPose XL",
            "filename": "control-lora-openposeXL2-rank256.safetensors",
            "source": "huggingface",
            "repo": "stabilityai/control-lora",
            "file": "control-lora-openposeXL2-rank256.safetensors",
        },
        {
            "name": "Canny XL",
            "filename": "control-lora-canny-rank256.safetensors",
            "source": "huggingface",
            "repo": "stabilityai/control-lora",
            "file": "control-lora-canny-rank256.safetensors",
        },
    ],
    "pulid": [
        {
            "name": "PuLID Flux v0.9.1",
            "filename": "pulid_flux_v0.9.1.safetensors",
            "source": "huggingface",
            "repo": "guozinan/PuLID",
            "file": "pulid_flux_v0.9.1.safetensors",
        },
    ],
    "insightface": [
        {
            "name": "AntelopeV2 (for PuLID/InsightFace)",
            "filename": "antelopev2.zip",
            "source": "note",
            "note": "Download from insightface and extract to ComfyUI/models/insightface/models/antelopev2/",
        },
    ],
}


def run_cmd(cmd, cwd=None, check=True):
    """Run a shell command and print output."""
    print(f"\n{'='*60}")
    print(f"  Running: {cmd}")
    print(f"{'='*60}")
    result = subprocess.run(
        cmd, shell=True, cwd=cwd, capture_output=False, text=True
    )
    if check and result.returncode != 0:
        print(f"  WARNING: Command exited with code {result.returncode}")
    return result


def check_gpu():
    """Detect GPU and print system info."""
    print("\n" + "=" * 60)
    print("  System Information")
    print("=" * 60)

    # Python version
    print(f"  Python: {sys.version}")

    # Check for nvidia-smi
    result = subprocess.run(
        "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader",
        shell=True, capture_output=True, text=True
    )
    if result.returncode == 0:
        gpu_info = result.stdout.strip()
        print(f"  GPU: {gpu_info}")
    else:
        print("  WARNING: nvidia-smi not found. No NVIDIA GPU detected.")
        print("  This pipeline requires an NVIDIA GPU with CUDA support.")

    # PyTorch
    try:
        import torch
        print(f"  PyTorch: {torch.__version__}")
        print(f"  CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  CUDA version: {torch.version.cuda}")
            print(f"  GPU (torch): {torch.cuda.get_device_name(0)}")
            vram = torch.cuda.get_device_properties(0).total_mem / (1024**3)
            print(f"  VRAM: {vram:.1f} GB")
    except ImportError:
        print("  PyTorch: Not installed yet")


def setup_comfyui(base_dir):
    """Clone ComfyUI and ComfyUI Manager."""
    comfyui_dir = base_dir / "ComfyUI"

    if comfyui_dir.exists():
        print(f"\n  ComfyUI already exists at {comfyui_dir}")
    else:
        print("\n  Cloning ComfyUI...")
        run_cmd(f"git clone {COMFYUI_REPO}", cwd=base_dir)

    # Install ComfyUI dependencies
    req_file = comfyui_dir / "requirements.txt"
    if req_file.exists():
        run_cmd(f"pip install -r {req_file}", check=False)

    # ComfyUI Manager
    manager_dir = comfyui_dir / "custom_nodes" / "ComfyUI-Manager"
    if manager_dir.exists():
        print(f"\n  ComfyUI Manager already exists at {manager_dir}")
    else:
        print("\n  Cloning ComfyUI Manager...")
        run_cmd(
            f"git clone {COMFYUI_MANAGER_REPO}",
            cwd=comfyui_dir / "custom_nodes"
        )

    return comfyui_dir


def install_extensions(comfyui_dir):
    """Clone all custom node repositories."""
    custom_nodes_dir = comfyui_dir / "custom_nodes"
    custom_nodes_dir.mkdir(exist_ok=True)

    for name, repo_url in CUSTOM_NODES.items():
        node_dir = custom_nodes_dir / name
        if node_dir.exists():
            print(f"\n  {name} already installed, pulling latest...")
            run_cmd("git pull", cwd=node_dir, check=False)
        else:
            print(f"\n  Installing {name}...")
            run_cmd(f"git clone {repo_url}", cwd=custom_nodes_dir, check=False)

        # Install node-specific requirements if they exist
        req_file = node_dir / "requirements.txt"
        if req_file.exists():
            run_cmd(f"pip install -r {req_file}", check=False)


def setup_model_directories(comfyui_dir):
    """Create all model directories."""
    model_dirs = [
        "checkpoints", "diffusion_models", "vae", "clip",
        "upscale_models", "controlnet", "ipadapter", "pulid",
        "insightface/models/antelopev2", "animatediff", "lora",
    ]
    for d in model_dirs:
        (comfyui_dir / "models" / d).mkdir(parents=True, exist_ok=True)
        print(f"  Created: models/{d}/")


def download_models(comfyui_dir):
    """Download models using huggingface-cli or wget."""
    print("\n" + "=" * 60)
    print("  Model Downloads")
    print("=" * 60)

    # Check if huggingface-cli is available
    hf_cli = shutil.which("huggingface-cli")
    if not hf_cli:
        print("  Installing huggingface_hub...")
        run_cmd("pip install huggingface_hub[cli]", check=False)

    for model_type, model_list in MODELS.items():
        target_dir = comfyui_dir / "models" / model_type
        target_dir.mkdir(parents=True, exist_ok=True)

        for model in model_list:
            target_file = target_dir / model["filename"]

            if target_file.exists():
                size_mb = target_file.stat().st_size / (1024 * 1024)
                print(f"\n  SKIP: {model['name']} already exists ({size_mb:.0f} MB)")
                continue

            if model["source"] == "note":
                print(f"\n  MANUAL: {model['name']}")
                print(f"    {model['note']}")
                continue

            print(f"\n  Downloading: {model['name']} -> {target_dir}/")

            if model["source"] == "huggingface":
                cmd = (
                    f"huggingface-cli download {model['repo']} {model['file']} "
                    f"--local-dir {target_dir} --local-dir-use-symlinks False"
                )
                run_cmd(cmd, check=False)
            elif model["source"] == "url":
                cmd = f"wget -c -O {target_file} {model['url']}"
                run_cmd(cmd, check=False)


def print_summary(comfyui_dir):
    """Print a summary of installed components."""
    print("\n" + "=" * 60)
    print("  Installation Summary")
    print("=" * 60)

    # Custom nodes
    custom_nodes_dir = comfyui_dir / "custom_nodes"
    if custom_nodes_dir.exists():
        nodes = [d.name for d in custom_nodes_dir.iterdir() if d.is_dir() and not d.name.startswith(".")]
        print(f"\n  Custom Nodes ({len(nodes)}):")
        for node in sorted(nodes):
            print(f"    - {node}")

    # Models
    models_dir = comfyui_dir / "models"
    if models_dir.exists():
        print(f"\n  Models:")
        for model_type_dir in sorted(models_dir.iterdir()):
            if model_type_dir.is_dir():
                files = list(model_type_dir.rglob("*"))
                model_files = [f for f in files if f.is_file() and f.suffix in ('.safetensors', '.ckpt', '.pth', '.gguf', '.bin')]
                if model_files:
                    print(f"    {model_type_dir.name}/:")
                    for f in model_files:
                        size_mb = f.stat().st_size / (1024 * 1024)
                        print(f"      {f.name} ({size_mb:.0f} MB)")

    print(f"\n  ComfyUI directory: {comfyui_dir}")
    print(f"  Start ComfyUI with:")
    print(f"    cd {comfyui_dir} && python main.py --listen 0.0.0.0 --port 8188")
    print()


def main():
    parser = argparse.ArgumentParser(description="AI Persona Pipeline - Environment Setup")
    parser.add_argument("--comfyui-dir", type=str, default="./ComfyUI",
                        help="ComfyUI installation directory")
    parser.add_argument("--skip-models", action="store_true",
                        help="Skip model downloads")
    parser.add_argument("--skip-extensions", action="store_true",
                        help="Skip custom node installation")
    parser.add_argument("--gpu-check-only", action="store_true",
                        help="Only check GPU and exit")
    args = parser.parse_args()

    base_dir = Path.cwd()
    comfyui_dir = Path(args.comfyui_dir).resolve()

    # Step 0: Check GPU
    check_gpu()
    if args.gpu_check_only:
        return

    # Step 1: Clone ComfyUI
    comfyui_dir = setup_comfyui(base_dir)

    # Step 2: Create model directories
    setup_model_directories(comfyui_dir)

    # Step 3: Install extensions
    if not args.skip_extensions:
        install_extensions(comfyui_dir)

    # Step 4: Download models
    if not args.skip_models:
        download_models(comfyui_dir)

    # Step 5: Print summary
    print_summary(comfyui_dir)

    print("Setup complete! Review any warnings above, then start ComfyUI.")


if __name__ == "__main__":
    main()
