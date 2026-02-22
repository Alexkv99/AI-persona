#!/usr/bin/env python3
"""
AI Persona Pipeline — Model Benchmark Evaluator

Runs each character consistency model through standardized test prompts,
measures face identity similarity, image quality, VRAM usage, and speed.
Outputs an HTML report with side-by-side comparisons and a CSV scorecard.

Usage:
    python scripts/benchmark.py --comfyui-url http://localhost:8188 --output ./output/benchmark/
    python scripts/benchmark.py --skip-generation --output ./output/benchmark/  # Evaluate existing images only
"""

import argparse
import csv
import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import requests
from PIL import Image
from rich.console import Console
from rich.table import Table

console = Console()

# ──────────────────────────────────────────────
# ComfyUI API Client
# ──────────────────────────────────────────────


class ComfyUIClient:
    """Minimal ComfyUI API client for queuing and retrieving workflow outputs."""

    def __init__(self, base_url="http://localhost:8188"):
        self.base_url = base_url.rstrip("/")

    def is_alive(self):
        try:
            r = requests.get(f"{self.base_url}/system_stats", timeout=5)
            return r.status_code == 200
        except requests.ConnectionError:
            return False

    def get_system_stats(self):
        r = requests.get(f"{self.base_url}/system_stats", timeout=10)
        return r.json()

    def queue_prompt(self, workflow: dict, client_id: str = "benchmark"):
        payload = {"prompt": workflow, "client_id": client_id}
        r = requests.post(f"{self.base_url}/prompt", json=payload, timeout=30)
        r.raise_for_status()
        return r.json()["prompt_id"]

    def get_history(self, prompt_id: str):
        r = requests.get(f"{self.base_url}/history/{prompt_id}", timeout=30)
        r.raise_for_status()
        return r.json()

    def wait_for_completion(self, prompt_id: str, timeout: int = 600, poll_interval: float = 2.0):
        """Poll until the prompt completes or times out."""
        start = time.time()
        while time.time() - start < timeout:
            history = self.get_history(prompt_id)
            if prompt_id in history:
                outputs = history[prompt_id].get("outputs", {})
                if outputs:
                    return outputs
            time.sleep(poll_interval)
        raise TimeoutError(f"Prompt {prompt_id} did not complete within {timeout}s")

    def get_vram_usage(self):
        """Get current GPU VRAM usage from ComfyUI system stats."""
        stats = self.get_system_stats()
        devices = stats.get("devices", [])
        if devices:
            dev = devices[0]
            vram_total = dev.get("vram_total", 0) / (1024**3)
            vram_free = dev.get("vram_free", 0) / (1024**3)
            return {"total_gb": vram_total, "free_gb": vram_free, "used_gb": vram_total - vram_free}
        return {"total_gb": 0, "free_gb": 0, "used_gb": 0}


# ──────────────────────────────────────────────
# Face Similarity Evaluator
# ──────────────────────────────────────────────


class FaceEvaluator:
    """Computes face identity similarity using InsightFace ArcFace embeddings."""

    def __init__(self):
        self.app = None
        self._init_insightface()

    def _init_insightface(self):
        try:
            from insightface.app import FaceAnalysis
            self.app = FaceAnalysis(
                name="buffalo_l",
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
            )
            self.app.prepare(ctx_id=0, det_size=(640, 640))
            console.print("[green]InsightFace loaded successfully[/green]")
        except ImportError:
            console.print("[yellow]WARNING: insightface not installed. Face similarity will be skipped.[/yellow]")
            console.print("  Install with: pip install insightface onnxruntime-gpu")
        except Exception as e:
            console.print(f"[yellow]WARNING: InsightFace init failed: {e}[/yellow]")

    def get_embedding(self, image_path: str) -> np.ndarray | None:
        """Extract face embedding from an image."""
        if self.app is None:
            return None
        img = np.array(Image.open(image_path).convert("RGB"))
        faces = self.app.get(img)
        if not faces:
            return None
        # Return embedding of the largest face
        largest = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        return largest.embedding

    def cosine_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Compute cosine similarity between two embeddings."""
        if emb1 is None or emb2 is None:
            return 0.0
        dot = np.dot(emb1, emb2)
        norm = np.linalg.norm(emb1) * np.linalg.norm(emb2)
        return float(dot / norm) if norm > 0 else 0.0

    def face_quality_score(self, image_path: str) -> dict:
        """Compute face quality metrics: detection confidence, bbox size."""
        if self.app is None:
            return {"detected": False, "confidence": 0.0, "face_area_ratio": 0.0}
        img = np.array(Image.open(image_path).convert("RGB"))
        faces = self.app.get(img)
        if not faces:
            return {"detected": False, "confidence": 0.0, "face_area_ratio": 0.0}
        largest = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        bbox = largest.bbox
        face_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        img_area = img.shape[0] * img.shape[1]
        return {
            "detected": True,
            "confidence": float(largest.det_score),
            "face_area_ratio": face_area / img_area if img_area > 0 else 0.0,
        }


# ──────────────────────────────────────────────
# Workflow Runner
# ──────────────────────────────────────────────


def load_workflow(workflow_path: str) -> dict:
    """Load a ComfyUI workflow JSON, stripping _meta keys."""
    with open(workflow_path) as f:
        data = json.load(f)
    # Remove top-level _meta (our metadata)
    data.pop("_meta", None)
    return data


def update_workflow_prompt(workflow: dict, prompt_text: str, seed: int) -> dict:
    """Update the text prompt and seed in a workflow."""
    wf = json.loads(json.dumps(workflow))  # deep copy
    for node_id, node in wf.items():
        cls = node.get("class_type", "")
        inputs = node.get("inputs", {})

        # Update text prompts (skip negative prompts)
        if cls == "CLIPTextEncode" and "text" in inputs:
            meta = node.get("_meta", {})
            title = meta.get("title", "").lower()
            if "negative" not in title:
                inputs["text"] = prompt_text

        # Update PhotoMaker encode text
        if cls == "PhotoMakerEncode" and "text" in inputs:
            # PhotoMaker uses 'img' trigger word
            inputs["text"] = prompt_text.replace(
                "photo of a young woman",
                "photo of a young woman img"
            )

        # Update Kontext edit instructions
        if cls == "CLIPTextEncode" and "Edit Instruction" in node.get("_meta", {}).get("title", ""):
            inputs["text"] = f"Change to match this description: {prompt_text}. Keep the same face and identity."

        # Update seed
        if cls == "KSampler" and "seed" in inputs:
            inputs["seed"] = seed

    # Remove _meta from nodes before sending to API
    clean = {}
    for node_id, node in wf.items():
        clean_node = {k: v for k, v in node.items() if k != "_meta"}
        clean[node_id] = clean_node
    return clean


def run_benchmark_generation(client: ComfyUIClient, workflow_path: str,
                              prompts: list, output_dir: Path, model_name: str) -> list:
    """Run a workflow for each test prompt and collect outputs."""
    workflow = load_workflow(workflow_path)
    results = []
    output_dir.mkdir(parents=True, exist_ok=True)

    for i, prompt_data in enumerate(prompts):
        prompt_id_str = prompt_data["id"]
        prompt_text = prompt_data["prompt"]
        seed = 42 + i  # Different seed per prompt for variety

        console.print(f"  [{i+1}/{len(prompts)}] {prompt_id_str}...")

        # Update workflow
        wf = update_workflow_prompt(workflow, prompt_text, seed)

        # Measure timing and VRAM
        vram_before = client.get_vram_usage()
        start_time = time.time()

        try:
            prompt_id = client.queue_prompt(wf)
            outputs = client.wait_for_completion(prompt_id, timeout=300)
            elapsed = time.time() - start_time
            vram_after = client.get_vram_usage()

            results.append({
                "model": model_name,
                "prompt_id": prompt_id_str,
                "prompt_text": prompt_text,
                "elapsed_seconds": elapsed,
                "vram_peak_gb": vram_after["used_gb"],
                "success": True,
                "output_dir": str(output_dir),
            })
            console.print(f"    Done in {elapsed:.1f}s, VRAM: {vram_after['used_gb']:.1f}GB")

        except Exception as e:
            elapsed = time.time() - start_time
            results.append({
                "model": model_name,
                "prompt_id": prompt_id_str,
                "prompt_text": prompt_text,
                "elapsed_seconds": elapsed,
                "vram_peak_gb": 0,
                "success": False,
                "error": str(e),
                "output_dir": str(output_dir),
            })
            console.print(f"    [red]FAILED: {e}[/red]")

    return results


# ──────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────


def evaluate_model_outputs(evaluator: FaceEvaluator, reference_image: str,
                            output_dir: Path, model_name: str) -> dict:
    """Evaluate all generated images for a model against the reference."""
    ref_embedding = evaluator.get_embedding(reference_image)

    image_extensions = {".png", ".jpg", ".jpeg", ".webp"}
    image_files = sorted([
        f for f in output_dir.rglob("*")
        if f.suffix.lower() in image_extensions and f.is_file()
    ])

    if not image_files:
        return {
            "model": model_name,
            "num_images": 0,
            "avg_similarity": 0.0,
            "min_similarity": 0.0,
            "max_similarity": 0.0,
            "std_similarity": 0.0,
            "face_detection_rate": 0.0,
            "avg_confidence": 0.0,
        }

    similarities = []
    confidences = []
    faces_detected = 0

    for img_path in image_files:
        emb = evaluator.get_embedding(str(img_path))
        quality = evaluator.face_quality_score(str(img_path))

        if quality["detected"]:
            faces_detected += 1
            confidences.append(quality["confidence"])

        if emb is not None and ref_embedding is not None:
            sim = evaluator.cosine_similarity(ref_embedding, emb)
            similarities.append(sim)

    n = len(image_files)
    return {
        "model": model_name,
        "num_images": n,
        "avg_similarity": float(np.mean(similarities)) if similarities else 0.0,
        "min_similarity": float(np.min(similarities)) if similarities else 0.0,
        "max_similarity": float(np.max(similarities)) if similarities else 0.0,
        "std_similarity": float(np.std(similarities)) if similarities else 0.0,
        "face_detection_rate": faces_detected / n if n > 0 else 0.0,
        "avg_confidence": float(np.mean(confidences)) if confidences else 0.0,
    }


# ──────────────────────────────────────────────
# Report Generation
# ──────────────────────────────────────────────


def generate_html_report(all_results: list, all_evaluations: list, output_dir: Path):
    """Generate an HTML report with side-by-side image comparisons."""
    html_path = output_dir / "benchmark_report.html"

    # Build image grid per model
    model_images = {}
    image_extensions = {".png", ".jpg", ".jpeg", ".webp"}
    for model_dir in output_dir.iterdir():
        if model_dir.is_dir() and model_dir.name != "report":
            images = sorted([
                f for f in model_dir.rglob("*")
                if f.suffix.lower() in image_extensions
            ])
            model_images[model_dir.name] = images

    html = f"""<!DOCTYPE html>
<html>
<head>
    <title>AI Persona Benchmark Report</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; margin: 2rem; background: #1a1a2e; color: #e0e0e0; }}
        h1 {{ color: #e94560; }}
        h2 {{ color: #0f3460; background: #16213e; padding: 0.5rem 1rem; border-radius: 4px; }}
        table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; }}
        th, td {{ border: 1px solid #333; padding: 0.5rem 1rem; text-align: center; }}
        th {{ background: #16213e; color: #e94560; }}
        tr:nth-child(even) {{ background: #16213e; }}
        .image-grid {{ display: flex; flex-wrap: wrap; gap: 1rem; margin: 1rem 0; }}
        .image-card {{ border: 1px solid #333; border-radius: 8px; overflow: hidden; width: 200px; }}
        .image-card img {{ width: 100%; height: 200px; object-fit: cover; }}
        .image-card .caption {{ padding: 0.5rem; font-size: 0.8rem; text-align: center; background: #16213e; }}
        .score-good {{ color: #4ecca3; font-weight: bold; }}
        .score-ok {{ color: #f0c040; }}
        .score-bad {{ color: #e94560; }}
        .timestamp {{ color: #666; font-size: 0.9rem; }}
    </style>
</head>
<body>
    <h1>AI Persona — Model Benchmark Report</h1>
    <p class="timestamp">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>

    <h2>Scorecard</h2>
    <table>
        <tr>
            <th>Model</th>
            <th>Images</th>
            <th>Avg Similarity</th>
            <th>Min Sim</th>
            <th>Max Sim</th>
            <th>Std Dev</th>
            <th>Face Det. Rate</th>
            <th>Avg Confidence</th>
        </tr>
"""

    for ev in sorted(all_evaluations, key=lambda x: x["avg_similarity"], reverse=True):
        sim = ev["avg_similarity"]
        sim_class = "score-good" if sim >= 0.6 else ("score-ok" if sim >= 0.4 else "score-bad")
        html += f"""        <tr>
            <td><strong>{ev['model']}</strong></td>
            <td>{ev['num_images']}</td>
            <td class="{sim_class}">{sim:.3f}</td>
            <td>{ev['min_similarity']:.3f}</td>
            <td>{ev['max_similarity']:.3f}</td>
            <td>{ev['std_similarity']:.3f}</td>
            <td>{ev['face_detection_rate']:.0%}</td>
            <td>{ev['avg_confidence']:.3f}</td>
        </tr>
"""

    html += """    </table>

    <h2>Performance</h2>
    <table>
        <tr>
            <th>Model</th>
            <th>Avg Time (s)</th>
            <th>Peak VRAM (GB)</th>
            <th>Success Rate</th>
        </tr>
"""

    # Aggregate generation results by model
    from collections import defaultdict
    model_perf = defaultdict(lambda: {"times": [], "vram": [], "success": 0, "total": 0})
    for r in all_results:
        m = model_perf[r["model"]]
        m["total"] += 1
        if r["success"]:
            m["success"] += 1
            m["times"].append(r["elapsed_seconds"])
            if r["vram_peak_gb"] > 0:
                m["vram"].append(r["vram_peak_gb"])

    for model_name, perf in sorted(model_perf.items()):
        avg_time = np.mean(perf["times"]) if perf["times"] else 0
        peak_vram = max(perf["vram"]) if perf["vram"] else 0
        success_rate = perf["success"] / perf["total"] if perf["total"] > 0 else 0
        html += f"""        <tr>
            <td><strong>{model_name}</strong></td>
            <td>{avg_time:.1f}</td>
            <td>{peak_vram:.1f}</td>
            <td>{success_rate:.0%}</td>
        </tr>
"""

    html += """    </table>

    <h2>Generated Images</h2>
"""

    for model_name, images in sorted(model_images.items()):
        html += f"""    <h3>{model_name}</h3>
    <div class="image-grid">
"""
        for img in images[:10]:
            rel_path = img.relative_to(output_dir)
            html += f"""        <div class="image-card">
            <img src="{rel_path}" alt="{img.stem}" loading="lazy">
            <div class="caption">{img.stem}</div>
        </div>
"""
        html += "    </div>\n"

    html += """
</body>
</html>"""

    html_path.write_text(html)
    console.print(f"\n[green]HTML report saved to: {html_path}[/green]")
    return html_path


def generate_csv_scorecard(all_evaluations: list, all_results: list, output_dir: Path):
    """Write a CSV scorecard summarizing all models."""
    csv_path = output_dir / "benchmark_scorecard.csv"

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Model", "Num Images", "Avg Similarity", "Min Similarity",
            "Max Similarity", "Std Similarity", "Face Detection Rate",
            "Avg Confidence", "Avg Time (s)", "Peak VRAM (GB)"
        ])

        from collections import defaultdict
        perf_map = defaultdict(lambda: {"times": [], "vram": []})
        for r in all_results:
            if r["success"]:
                perf_map[r["model"]]["times"].append(r["elapsed_seconds"])
                if r["vram_peak_gb"] > 0:
                    perf_map[r["model"]]["vram"].append(r["vram_peak_gb"])

        for ev in sorted(all_evaluations, key=lambda x: x["avg_similarity"], reverse=True):
            perf = perf_map[ev["model"]]
            avg_time = np.mean(perf["times"]) if perf["times"] else 0
            peak_vram = max(perf["vram"]) if perf["vram"] else 0
            writer.writerow([
                ev["model"], ev["num_images"], f"{ev['avg_similarity']:.4f}",
                f"{ev['min_similarity']:.4f}", f"{ev['max_similarity']:.4f}",
                f"{ev['std_similarity']:.4f}", f"{ev['face_detection_rate']:.2%}",
                f"{ev['avg_confidence']:.4f}", f"{avg_time:.1f}", f"{peak_vram:.1f}"
            ])

    console.print(f"[green]CSV scorecard saved to: {csv_path}[/green]")
    return csv_path


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────


MODELS_CONFIG = {
    "pulid_flux": {
        "name": "PuLID Flux II",
        "workflow": "workflows/benchmark/pulid_flux_test.json",
    },
    "kontext": {
        "name": "Flux.1 Kontext dev",
        "workflow": "workflows/benchmark/kontext_test.json",
    },
    "photomaker": {
        "name": "PhotoMaker V2",
        "workflow": "workflows/benchmark/photomaker_test.json",
    },
    "consistentid": {
        "name": "ConsistentID",
        "workflow": "workflows/benchmark/consistentid_test.json",
    },
    "dreamo": {
        "name": "DreamO v1.1",
        "workflow": "workflows/benchmark/dreamo_test.json",
    },
}


def main():
    parser = argparse.ArgumentParser(description="AI Persona Benchmark Evaluator")
    parser.add_argument("--comfyui-url", type=str, default="http://localhost:8188",
                        help="ComfyUI API URL")
    parser.add_argument("--output", type=str, default="./output/benchmark/",
                        help="Output directory for benchmark results")
    parser.add_argument("--reference", type=str, default="./reference_images/reference_face.png",
                        help="Reference face image path")
    parser.add_argument("--prompts", type=str, default="./benchmark_prompts.json",
                        help="Path to benchmark prompts JSON")
    parser.add_argument("--models", type=str, nargs="*", default=None,
                        help="Specific models to test (e.g., pulid_flux kontext). Default: all.")
    parser.add_argument("--skip-generation", action="store_true",
                        help="Skip generation, only evaluate existing images")
    parser.add_argument("--skip-evaluation", action="store_true",
                        help="Skip evaluation, only generate images")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load prompts
    with open(args.prompts) as f:
        prompts_data = json.load(f)
    test_prompts = prompts_data["test_prompts"]

    # Select models
    models_to_test = args.models or list(MODELS_CONFIG.keys())
    console.print(f"\n[bold]Models to benchmark:[/bold] {', '.join(models_to_test)}")
    console.print(f"[bold]Test prompts:[/bold] {len(test_prompts)}")

    all_results = []
    all_evaluations = []

    # Phase 1: Generation
    if not args.skip_generation:
        client = ComfyUIClient(args.comfyui_url)
        if not client.is_alive():
            console.print(f"[red]ERROR: ComfyUI not reachable at {args.comfyui_url}[/red]")
            console.print("Start ComfyUI first: cd ComfyUI && python main.py --listen 0.0.0.0 --port 8188")
            return

        console.print(f"\n[bold]ComfyUI connected.[/bold]")
        stats = client.get_system_stats()
        devices = stats.get("devices", [{}])
        if devices:
            console.print(f"  GPU: {devices[0].get('name', 'Unknown')}")
            vram = devices[0].get("vram_total", 0) / (1024**3)
            console.print(f"  VRAM: {vram:.1f} GB")

        for model_key in models_to_test:
            if model_key not in MODELS_CONFIG:
                console.print(f"[yellow]Unknown model: {model_key}. Skipping.[/yellow]")
                continue

            config = MODELS_CONFIG[model_key]
            model_output_dir = output_dir / model_key
            console.print(f"\n{'='*60}")
            console.print(f"  Benchmarking: {config['name']}")
            console.print(f"{'='*60}")

            workflow_path = config["workflow"]
            if not Path(workflow_path).exists():
                console.print(f"[red]Workflow not found: {workflow_path}[/red]")
                continue

            results = run_benchmark_generation(
                client, workflow_path, test_prompts, model_output_dir, config["name"]
            )
            all_results.extend(results)

    # Phase 2: Evaluation
    if not args.skip_evaluation:
        console.print(f"\n{'='*60}")
        console.print("  Evaluating Results")
        console.print(f"{'='*60}")

        evaluator = FaceEvaluator()

        for model_key in models_to_test:
            if model_key not in MODELS_CONFIG:
                continue
            config = MODELS_CONFIG[model_key]
            model_output_dir = output_dir / model_key

            if not model_output_dir.exists():
                console.print(f"[yellow]No output directory for {config['name']}. Skipping eval.[/yellow]")
                continue

            console.print(f"\n  Evaluating: {config['name']}...")
            evaluation = evaluate_model_outputs(
                evaluator, args.reference, model_output_dir, config["name"]
            )
            all_evaluations.append(evaluation)

        # Print summary table
        table = Table(title="Benchmark Results", show_header=True, header_style="bold magenta")
        table.add_column("Model", style="bold")
        table.add_column("Avg Similarity", justify="center")
        table.add_column("Std Dev", justify="center")
        table.add_column("Face Det. Rate", justify="center")

        for ev in sorted(all_evaluations, key=lambda x: x["avg_similarity"], reverse=True):
            sim = ev["avg_similarity"]
            sim_str = f"[green]{sim:.3f}[/green]" if sim >= 0.6 else (
                f"[yellow]{sim:.3f}[/yellow]" if sim >= 0.4 else f"[red]{sim:.3f}[/red]"
            )
            table.add_row(
                ev["model"],
                sim_str,
                f"{ev['std_similarity']:.3f}",
                f"{ev['face_detection_rate']:.0%}"
            )

        console.print()
        console.print(table)

    # Phase 3: Reports
    if all_evaluations or all_results:
        generate_html_report(all_results, all_evaluations, output_dir)
        generate_csv_scorecard(all_evaluations, all_results, output_dir)

    console.print("\n[bold green]Benchmark complete![/bold green]")


if __name__ == "__main__":
    main()
