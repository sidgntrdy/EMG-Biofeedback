#!/usr/bin/env python3
"""
Create two GIFs from burst spectrum images:
  1) burst_xx_warblet.png → warblet_strokes.gif
  2) burst_xx_cwt.png    → cwt_strokes.gif

Shows how the spectrum changes stroke-by-stroke. Images are sorted by burst index (01, 02, ...).

Requires: Pillow. Install with: pip install Pillow
  (If using a venv: python3 -m venv .venv && .venv/bin/pip install Pillow)
"""

from pathlib import Path
import re


def natural_sort_key(s: str) -> tuple:
    """Sort key so burst_01, burst_02, ..., burst_11 order correctly."""
    m = re.search(r"burst_(\d+)", s, re.IGNORECASE)
    return (int(m.group(1)),) if m else (0,)


def collect_burst_images(dir_path: Path, suffix: str) -> list[Path]:
    """Collect burst_XX_<suffix>.png paths sorted by burst index."""
    pattern = f"burst_*_{suffix}.png"
    paths = list(dir_path.glob(pattern))
    paths.sort(key=lambda p: natural_sort_key(p.name))
    return paths


def create_gif(image_paths: list[Path], out_path: Path, duration_ms: int = 800, loop: int = 0) -> None:
    """Create a GIF from a list of image paths. duration_ms per frame; loop=0 means infinite."""
    try:
        from PIL import Image
    except ImportError:
        raise SystemExit("Pillow is required. Install with: pip install Pillow")

    if not image_paths:
        raise SystemExit(f"No images found for {out_path.name}")

    frames = []
    for p in image_paths:
        img = Image.open(p).convert("RGB")
        frames.append(img)

    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=loop,
    )
    print(f"Saved {out_path} ({len(frames)} frames, {duration_ms} ms/frame)")


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    in_dir = script_dir / "row_full_outputs"
    if not in_dir.is_dir():
        raise SystemExit(f"Directory not found: {in_dir}")

    warblet_paths = collect_burst_images(in_dir, "warblet")
    cwt_paths = collect_burst_images(in_dir, "cwt")

    create_gif(warblet_paths, in_dir / "warblet_strokes.gif", duration_ms=800)
    create_gif(cwt_paths, in_dir / "cwt_strokes.gif", duration_ms=800)


if __name__ == "__main__":
    main()
