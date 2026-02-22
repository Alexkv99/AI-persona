#!/usr/bin/env python3
"""
AI Persona Pipeline — Batch Scene Generator

Reads scene definitions from a CSV file and generates images for each scene
via the ComfyUI API. Supports multiple variations per scene.

Usage:
    python scripts/batch_generate.py --scenes scenes.csv --workflow workflows/posed_shoot.json --output ./output/shoots/
    python scripts/batch_generate.py --scenes scenes.csv --workflow workflows/posed_shoot.json --variations 3
"""

import argparse
import csv
import json
import os
import time
from datetime import datetime
from pathlib import Path

import requests
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn

console = Console()


class ComfyUIClient:
    """Minimal ComfyUI API client."""

    def __init__(self, base_url="http://localhost:8188"):
        self.base_url = base_url.rstrip("/")

    def is_alive(self):
        try:
            return requests.get(f"{self.base_url}/system_stats", timeout=5).status_code == 200
        except requests.ConnectionError:
            return False

    def queue_prompt(self, workflow: dict):
        r = requests.post(f"{self.base_url}/prompt", json={"prompt": workflow}, timeout=30)
        r.raise_for_status()
        return r.json()["prompt_id"]

    def get_history(self, prompt_id: str):
        r = requests.get(f"{self.base_url}/history/{prompt_id}", timeout=30)
        return r.json()

    def wait_for_completion(self, prompt_id: str, timeout: int = 600):
        start = time.time()
        while time.time() - start < timeout:
            history = self.get_history(prompt_id)
            if prompt_id in history and history[prompt_id].get("outputs"):
                return history[prompt_id]["outputs"]
            time.sleep(2)
        raise TimeoutError(f"Prompt {prompt_id} timed out after {timeout}s")


def load_scenes(csv_path: str) -> list:
    """Load scene definitions from CSV."""
    scenes = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            scenes.append(row)
    return scenes


def build_prompt(scene: dict, negative_prompt: str) -> str:
    """Build a generation prompt from scene definition."""
    parts = ["photo of a young woman"]
    if scene.get("outfit_description"):
        parts.append(f"wearing {scene['outfit_description']}")
    if scene.get("pose"):
        parts.append(scene["pose"])
    if scene.get("background"):
        parts.append(scene["background"])
    if scene.get("mood"):
        parts.append(f"{scene['mood']} mood")
    parts.extend(["high quality", "detailed face", "sharp focus", "8k"])
    return ", ".join(parts)


def update_workflow(workflow: dict, prompt: str, seed: int, output_prefix: str) -> dict:
    """Update a ComfyUI workflow with a new prompt, seed, and output prefix."""
    wf = json.loads(json.dumps(workflow))

    for node_id, node in wf.items():
        cls = node.get("class_type", "")
        inputs = node.get("inputs", {})
        meta = node.get("_meta", {})
        title = meta.get("title", "").lower()

        # Update positive prompt
        if cls == "CLIPTextEncode" and "text" in inputs and "negative" not in title:
            inputs["text"] = prompt

        # Update PhotoMaker prompt
        if cls == "PhotoMakerEncode" and "text" in inputs:
            inputs["text"] = prompt.replace(
                "photo of a young woman",
                "photo of a young woman img"
            )

        # Update seed
        if cls == "KSampler" and "seed" in inputs:
            inputs["seed"] = seed

        # Update output filename
        if cls == "SaveImage" and "filename_prefix" in inputs:
            inputs["filename_prefix"] = output_prefix

    # Strip _meta for API
    clean = {}
    for node_id, node in wf.items():
        clean[node_id] = {k: v for k, v in node.items() if k != "_meta"}
    return clean


def generate_gallery_html(output_dir: Path, scenes: list):
    """Generate an HTML gallery of all produced images."""
    html_path = output_dir / "gallery.html"
    image_extensions = {".png", ".jpg", ".jpeg", ".webp"}

    html = """<!DOCTYPE html>
<html>
<head>
    <title>AI Persona — Scene Gallery</title>
    <style>
        body { font-family: sans-serif; margin: 2rem; background: #111; color: #eee; }
        h1 { color: #e94560; }
        h2 { color: #4ecca3; border-bottom: 1px solid #333; padding-bottom: 0.5rem; }
        .scene { margin: 2rem 0; }
        .images { display: flex; flex-wrap: wrap; gap: 1rem; }
        .images img { width: 300px; height: 300px; object-fit: cover; border-radius: 8px; border: 2px solid #333; }
        .meta { color: #888; font-size: 0.9rem; margin: 0.5rem 0; }
    </style>
</head>
<body>
    <h1>Scene Gallery</h1>
"""

    for scene_dir in sorted(output_dir.iterdir()):
        if not scene_dir.is_dir():
            continue
        images = sorted([
            f for f in scene_dir.rglob("*")
            if f.suffix.lower() in image_extensions
        ])
        if not images:
            continue

        html += f'    <div class="scene">\n'
        html += f'        <h2>{scene_dir.name}</h2>\n'
        html += f'        <div class="images">\n'
        for img in images:
            rel = img.relative_to(output_dir)
            html += f'            <img src="{rel}" alt="{img.stem}" loading="lazy">\n'
        html += f'        </div>\n'
        html += f'    </div>\n'

    html += "</body>\n</html>"
    html_path.write_text(html)
    console.print(f"[green]Gallery saved to: {html_path}[/green]")


def main():
    parser = argparse.ArgumentParser(description="Batch scene generator via ComfyUI API")
    parser.add_argument("--scenes", type=str, default="scenes.csv", help="Path to scenes CSV")
    parser.add_argument("--workflow", type=str, required=True, help="ComfyUI workflow JSON to use")
    parser.add_argument("--output", type=str, default="./output/shoots/", help="Output directory")
    parser.add_argument("--variations", type=int, default=3, help="Variations per scene")
    parser.add_argument("--comfyui-url", type=str, default="http://localhost:8188")
    parser.add_argument("--base-seed", type=int, default=42, help="Base random seed")
    args = parser.parse_args()

    output_dir = Path(args.output) / datetime.now().strftime("%Y%m%d")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load scenes
    scenes = load_scenes(args.scenes)
    console.print(f"Loaded {len(scenes)} scenes from {args.scenes}")

    # Load workflow
    with open(args.workflow) as f:
        base_workflow = json.load(f)
    base_workflow.pop("_meta", None)

    # Connect to ComfyUI
    client = ComfyUIClient(args.comfyui_url)
    if not client.is_alive():
        console.print(f"[red]ComfyUI not reachable at {args.comfyui_url}[/red]")
        return

    neg_prompt = "deformed, ugly, bad anatomy, bad hands, extra fingers, blurry, watermark, text, low quality"
    total_images = len(scenes) * args.variations

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        console=console,
    ) as progress:
        task = progress.add_task("Generating...", total=total_images)

        for scene in scenes:
            scene_name = scene.get("scene_name", "unnamed").replace(" ", "_").lower()
            scene_dir = output_dir / scene_name
            scene_dir.mkdir(parents=True, exist_ok=True)

            prompt = build_prompt(scene, neg_prompt)
            console.print(f"\n[bold]{scene_name}[/bold]: {prompt[:80]}...")

            for v in range(args.variations):
                seed = args.base_seed + hash(scene_name) % 10000 + v * 100
                output_prefix = f"shoots/{datetime.now().strftime('%Y%m%d')}/{scene_name}/v{v+1}"

                wf = update_workflow(base_workflow, prompt, seed, output_prefix)

                try:
                    prompt_id = client.queue_prompt(wf)
                    client.wait_for_completion(prompt_id, timeout=300)
                    progress.update(task, advance=1)
                except Exception as e:
                    console.print(f"  [red]Failed variation {v+1}: {e}[/red]")
                    progress.update(task, advance=1)

    # Generate gallery
    generate_gallery_html(output_dir, scenes)
    console.print(f"\n[bold green]Batch generation complete! Output: {output_dir}[/bold green]")


if __name__ == "__main__":
    main()
