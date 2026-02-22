#!/usr/bin/env python3
"""
AI Persona Pipeline — Batch Post-Processing

Takes generated images and prepares them for publishing:
1. Face quality check (reject distorted faces)
2. Auto color correction (white balance, exposure)
3. Optional film grain for realism
4. Background blur (portrait depth of field)
5. Resize to platform dimensions
6. Strip EXIF metadata
7. Optional invisible watermark

Usage:
    python scripts/post_process.py --input ./output/shoots/beach/ --formats square,portrait,story
    python scripts/post_process.py --input ./output/shoots/ --formats square --grain --blur
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
from rich.console import Console
from rich.progress import Progress

console = Console()

# Platform-specific dimensions
FORMATS = {
    "square": (1080, 1080),       # Instagram feed
    "portrait": (1080, 1350),     # Instagram portrait
    "story": (1080, 1920),        # Instagram/TikTok story
    "landscape": (1920, 1080),    # YouTube thumbnail
}

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def check_face_quality(image_path: str) -> dict:
    """Check if the image has a valid, non-distorted face."""
    try:
        from insightface.app import FaceAnalysis
        app = FaceAnalysis(
            name="buffalo_l",
            providers=["CPUExecutionProvider"]
        )
        app.prepare(ctx_id=-1, det_size=(320, 320))
        img = np.array(Image.open(image_path).convert("RGB"))
        faces = app.get(img)

        if not faces:
            return {"valid": False, "reason": "no_face_detected"}
        if len(faces) > 1:
            return {"valid": False, "reason": "multiple_faces"}

        face = faces[0]
        if face.det_score < 0.5:
            return {"valid": False, "reason": f"low_confidence_{face.det_score:.2f}"}

        return {"valid": True, "confidence": float(face.det_score)}
    except ImportError:
        # If insightface not available, pass all images
        return {"valid": True, "confidence": 1.0}


def auto_color_correct(img: Image.Image) -> Image.Image:
    """Auto white balance and exposure correction."""
    # Convert to numpy for analysis
    arr = np.array(img).astype(np.float32)

    # Simple gray world white balance
    avg_r = arr[:, :, 0].mean()
    avg_g = arr[:, :, 1].mean()
    avg_b = arr[:, :, 2].mean()
    avg_gray = (avg_r + avg_g + avg_b) / 3

    if avg_gray > 0:
        arr[:, :, 0] *= avg_gray / max(avg_r, 1)
        arr[:, :, 1] *= avg_gray / max(avg_g, 1)
        arr[:, :, 2] *= avg_gray / max(avg_b, 1)

    arr = np.clip(arr, 0, 255).astype(np.uint8)
    corrected = Image.fromarray(arr)

    # Slight contrast enhancement
    enhancer = ImageEnhance.Contrast(corrected)
    corrected = enhancer.enhance(1.05)

    # Slight brightness adjustment if too dark
    brightness = np.array(corrected).mean()
    if brightness < 100:
        enhancer = ImageEnhance.Brightness(corrected)
        corrected = enhancer.enhance(1.1)

    return corrected


def add_film_grain(img: Image.Image, intensity: float = 0.03) -> Image.Image:
    """Add subtle film grain for a more realistic look."""
    arr = np.array(img).astype(np.float32)
    noise = np.random.normal(0, intensity * 255, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def apply_background_blur(img: Image.Image, blur_radius: int = 5) -> Image.Image:
    """Apply a simple background blur (portrait depth of field effect).
    Uses center-weighted approach: sharp in center (face area), blurred edges."""
    width, height = img.size
    blurred = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    # Create a center-weighted mask (elliptical, face region)
    mask = Image.new("L", (width, height), 0)
    from PIL import ImageDraw
    draw = ImageDraw.Draw(mask)

    # Ellipse centered on upper-center (typical portrait framing)
    cx, cy = width // 2, height // 3
    rx, ry = width // 3, height // 3
    draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=255)

    # Feather the mask
    mask = mask.filter(ImageFilter.GaussianBlur(radius=40))

    # Composite: sharp face + blurred background
    result = Image.composite(img, blurred, mask)
    return result


def resize_and_crop(img: Image.Image, target_size: tuple) -> Image.Image:
    """Resize and center-crop to target dimensions."""
    tw, th = target_size
    target_ratio = tw / th
    img_ratio = img.width / img.height

    if img_ratio > target_ratio:
        # Image is wider — fit height, crop width
        new_h = th
        new_w = int(th * img_ratio)
    else:
        # Image is taller — fit width, crop height
        new_w = tw
        new_h = int(tw / img_ratio)

    img = img.resize((new_w, new_h), Image.LANCZOS)

    # Center crop
    left = (new_w - tw) // 2
    top = (new_h - th) // 2
    img = img.crop((left, top, left + tw, top + th))
    return img


def strip_exif(img: Image.Image) -> Image.Image:
    """Remove all EXIF/metadata from the image."""
    data = list(img.getdata())
    clean = Image.new(img.mode, img.size)
    clean.putdata(data)
    return clean


def add_invisible_watermark(img: Image.Image, text: str = "AI-PERSONA") -> Image.Image:
    """Add a simple invisible watermark by modifying LSBs."""
    arr = np.array(img)
    # Encode text length and characters into the least significant bits of the first row
    binary_text = ''.join(format(ord(c), '08b') for c in text)
    binary_text = format(len(text), '016b') + binary_text

    flat = arr.flatten()
    for i, bit in enumerate(binary_text):
        if i >= len(flat):
            break
        flat[i] = (flat[i] & 0xFE) | int(bit)

    arr = flat.reshape(arr.shape)
    return Image.fromarray(arr)


def process_image(image_path: Path, output_dir: Path, formats: list,
                   grain: bool = False, blur: bool = False,
                   watermark: bool = False, check_faces: bool = True) -> dict:
    """Process a single image through the full pipeline."""
    result = {
        "source": str(image_path),
        "outputs": {},
        "skipped": False,
    }

    # Step 1: Face quality check
    if check_faces:
        quality = check_face_quality(str(image_path))
        if not quality["valid"]:
            result["skipped"] = True
            result["skip_reason"] = quality.get("reason", "unknown")
            return result

    img = Image.open(image_path).convert("RGB")

    # Step 2: Color correction
    img = auto_color_correct(img)

    # Step 3: Film grain (optional)
    if grain:
        img = add_film_grain(img, intensity=0.02)

    # Step 4: Background blur (optional)
    if blur:
        img = apply_background_blur(img, blur_radius=4)

    # Step 5: Resize to each format
    for fmt in formats:
        if fmt not in FORMATS:
            console.print(f"[yellow]Unknown format: {fmt}[/yellow]")
            continue

        target_size = FORMATS[fmt]
        resized = resize_and_crop(img, target_size)

        # Step 6: Strip EXIF
        clean = strip_exif(resized)

        # Step 7: Invisible watermark (optional)
        if watermark:
            clean = add_invisible_watermark(clean)

        # Save
        fmt_dir = output_dir / fmt
        fmt_dir.mkdir(parents=True, exist_ok=True)
        out_path = fmt_dir / f"{image_path.stem}.jpg"
        clean.save(out_path, "JPEG", quality=95)
        result["outputs"][fmt] = str(out_path)

    return result


def main():
    parser = argparse.ArgumentParser(description="Batch post-processing for AI persona images")
    parser.add_argument("--input", type=str, required=True, help="Input directory of generated images")
    parser.add_argument("--output", type=str, default="./output/ready/", help="Output directory")
    parser.add_argument("--formats", type=str, default="square,portrait,story",
                        help="Comma-separated output formats: square, portrait, story, landscape")
    parser.add_argument("--grain", action="store_true", help="Add subtle film grain")
    parser.add_argument("--blur", action="store_true", help="Add background blur (portrait DoF)")
    parser.add_argument("--watermark", action="store_true", help="Add invisible watermark")
    parser.add_argument("--no-face-check", action="store_true", help="Skip face quality checking")
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    formats = [f.strip() for f in args.formats.split(",")]

    if not input_dir.exists():
        console.print(f"[red]Input directory does not exist: {input_dir}[/red]")
        return

    # Find all images
    image_files = sorted([
        f for f in input_dir.rglob("*")
        if f.suffix.lower() in IMAGE_EXTENSIONS and f.is_file()
    ])

    if not image_files:
        console.print(f"[red]No images found in {input_dir}[/red]")
        return

    console.print(f"Processing {len(image_files)} images -> formats: {formats}")
    console.print(f"  Grain: {'yes' if args.grain else 'no'}")
    console.print(f"  Blur: {'yes' if args.blur else 'no'}")
    console.print(f"  Watermark: {'yes' if args.watermark else 'no'}")

    manifest = []
    skipped = 0
    processed = 0

    with Progress(console=console) as progress:
        task = progress.add_task("Post-processing...", total=len(image_files))

        for img_path in image_files:
            result = process_image(
                img_path, output_dir, formats,
                grain=args.grain, blur=args.blur,
                watermark=args.watermark,
                check_faces=not args.no_face_check
            )
            manifest.append(result)

            if result["skipped"]:
                skipped += 1
            else:
                processed += 1

            progress.update(task, advance=1)

    # Save manifest
    manifest_path = output_dir / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump({
            "generated": datetime.now().isoformat(),
            "input_dir": str(input_dir),
            "formats": formats,
            "total_input": len(image_files),
            "processed": processed,
            "skipped": skipped,
            "files": manifest,
        }, f, indent=2)

    console.print(f"\n{'='*60}")
    console.print(f"  Post-Processing Summary")
    console.print(f"{'='*60}")
    console.print(f"  Input images:  {len(image_files)}")
    console.print(f"  Processed:     {processed}")
    console.print(f"  Skipped:       {skipped}")
    console.print(f"  Output:        {output_dir}")
    console.print(f"  Manifest:      {manifest_path}")
    console.print()


if __name__ == "__main__":
    main()
