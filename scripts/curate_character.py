#!/usr/bin/env python3
"""
AI Persona Pipeline — Character Image Curation

Selects the most consistent, high-quality character images from a batch by:
1. Detecting faces and scoring quality (sharpness, symmetry, confidence)
2. Extracting face embeddings and clustering by similarity
3. Picking the tightest cluster of N images
4. Auto-generating captions for each selected image

Usage:
    python scripts/curate_character.py --input ./output/character_base/ --output ./reference_images/ --count 5
    python scripts/curate_character.py --input ./output/character_base/ --output ./training_data/ --count 25 --captions
"""

import argparse
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from rich.console import Console
from rich.table import Table

console = Console()

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def load_insightface():
    """Initialize InsightFace for face detection and embedding."""
    try:
        from insightface.app import FaceAnalysis
        app = FaceAnalysis(
            name="buffalo_l",
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
        )
        app.prepare(ctx_id=0, det_size=(640, 640))
        console.print("[green]InsightFace loaded[/green]")
        return app
    except ImportError:
        console.print("[red]ERROR: insightface required. Install: pip install insightface onnxruntime-gpu[/red]")
        raise


def analyze_images(app, image_dir: Path) -> list:
    """Analyze all images in a directory: detect faces, extract embeddings, score quality."""
    image_files = sorted([
        f for f in image_dir.rglob("*")
        if f.suffix.lower() in IMAGE_EXTENSIONS and f.is_file()
    ])

    if not image_files:
        console.print(f"[red]No images found in {image_dir}[/red]")
        return []

    console.print(f"Analyzing {len(image_files)} images...")
    results = []

    for img_path in image_files:
        img_pil = Image.open(img_path).convert("RGB")
        img_np = np.array(img_pil)
        faces = app.get(img_np)

        if len(faces) != 1:
            console.print(f"  [yellow]SKIP: {img_path.name} ({len(faces)} faces detected)[/yellow]")
            continue

        face = faces[0]
        bbox = face.bbox
        face_w = bbox[2] - bbox[0]
        face_h = bbox[3] - bbox[1]
        face_area = face_w * face_h
        img_area = img_np.shape[0] * img_np.shape[1]

        # Compute image sharpness (Laplacian variance)
        try:
            import cv2
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            # Crop face region for sharpness measurement
            x1, y1 = max(0, int(bbox[0])), max(0, int(bbox[1]))
            x2, y2 = min(img_np.shape[1], int(bbox[2])), min(img_np.shape[0], int(bbox[3]))
            face_crop = gray[y1:y2, x1:x2]
            sharpness = cv2.Laplacian(face_crop, cv2.CV_64F).var()
        except ImportError:
            sharpness = 0.0

        results.append({
            "path": img_path,
            "embedding": face.embedding,
            "confidence": float(face.det_score),
            "face_area_ratio": face_area / img_area if img_area > 0 else 0,
            "sharpness": sharpness,
            "face_w": face_w,
            "face_h": face_h,
        })

    console.print(f"  Valid images (exactly 1 face): {len(results)} / {len(image_files)}")
    return results


def cluster_and_select(results: list, count: int) -> list:
    """Find the tightest cluster of N images by face embedding similarity."""
    if len(results) <= count:
        console.print(f"  Only {len(results)} valid images, selecting all.")
        return results

    embeddings = np.array([r["embedding"] for r in results])
    # Normalize
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings_norm = embeddings / norms

    # Compute pairwise cosine similarity matrix
    sim_matrix = embeddings_norm @ embeddings_norm.T

    # Score each image by its average similarity to all others
    avg_similarities = sim_matrix.mean(axis=1)

    # Compute a composite quality score
    # Weighted combination: similarity (0.5) + confidence (0.2) + sharpness (0.2) + face_area (0.1)
    confidences = np.array([r["confidence"] for r in results])
    sharpnesses = np.array([r["sharpness"] for r in results])
    face_areas = np.array([r["face_area_ratio"] for r in results])

    # Normalize each metric to [0, 1]
    def normalize(arr):
        mn, mx = arr.min(), arr.max()
        return (arr - mn) / (mx - mn + 1e-8)

    scores = (
        0.5 * normalize(avg_similarities) +
        0.2 * normalize(confidences) +
        0.2 * normalize(sharpnesses) +
        0.1 * normalize(face_areas)
    )

    # Select top N by composite score
    top_indices = np.argsort(scores)[::-1][:count]
    selected = [results[i] for i in top_indices]

    # Report
    console.print(f"\n  Selected {len(selected)} images by composite score:")
    for i, idx in enumerate(top_indices):
        r = results[idx]
        console.print(
            f"    {i+1}. {r['path'].name}  "
            f"sim={avg_similarities[idx]:.3f}  "
            f"conf={r['confidence']:.3f}  "
            f"sharp={r['sharpness']:.0f}  "
            f"score={scores[idx]:.3f}"
        )

    return selected


def generate_captions(selected: list, output_dir: Path):
    """Auto-generate captions for selected images using BLIP-2 or simple template."""
    console.print("\n  Generating captions...")

    # Try BLIP-2 first
    try:
        from transformers import BlipProcessor, BlipForConditionalGeneration
        import torch

        processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
        model = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-large",
            torch_dtype=torch.float16
        ).to("cuda" if torch.cuda.is_available() else "cpu")

        for r in selected:
            img = Image.open(r["path"]).convert("RGB")
            inputs = processor(img, return_tensors="pt").to(model.device)
            out = model.generate(**inputs, max_new_tokens=50)
            caption = processor.decode(out[0], skip_special_tokens=True)

            caption_file = output_dir / (r["path"].stem + ".txt")
            caption_file.write_text(caption)
            console.print(f"    {r['path'].name}: {caption}")

        console.print("  [green]Captions generated with BLIP[/green]")
        return

    except ImportError:
        console.print("  [yellow]BLIP not available, using template captions[/yellow]")

    # Fallback: simple template captions
    for r in selected:
        caption = "a photo of ohgirl, a young woman, high quality, detailed face, sharp focus"
        caption_file = output_dir / (r["path"].stem + ".txt")
        caption_file.write_text(caption)

    console.print("  [green]Template captions written (trigger word: ohgirl)[/green]")


def main():
    parser = argparse.ArgumentParser(description="Curate character images by face consistency")
    parser.add_argument("--input", type=str, required=True, help="Input image directory")
    parser.add_argument("--output", type=str, required=True, help="Output directory for selected images")
    parser.add_argument("--count", type=int, default=5, help="Number of images to select")
    parser.add_argument("--captions", action="store_true", help="Generate caption .txt files alongside images")
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_dir.exists():
        console.print(f"[red]Input directory does not exist: {input_dir}[/red]")
        return

    # Step 1: Analyze
    app = load_insightface()
    results = analyze_images(app, input_dir)

    if not results:
        console.print("[red]No valid images to curate.[/red]")
        return

    # Step 2: Cluster and select
    selected = cluster_and_select(results, args.count)

    # Step 3: Copy to output
    console.print(f"\n  Copying {len(selected)} images to {output_dir}/")
    for r in selected:
        dst = output_dir / r["path"].name
        shutil.copy2(r["path"], dst)

    # Step 4: Captions (optional)
    if args.captions:
        generate_captions(selected, output_dir)

    # Summary
    console.print(f"\n{'='*60}")
    console.print(f"  Curation Summary")
    console.print(f"{'='*60}")
    console.print(f"  Input images:    {len(list(input_dir.rglob('*')))}")
    console.print(f"  Valid (1 face):  {len(results)}")
    console.print(f"  Selected:        {len(selected)}")
    console.print(f"  Output:          {output_dir}")
    if args.captions:
        console.print(f"  Captions:        Yes (.txt files)")
    console.print()


if __name__ == "__main__":
    main()
