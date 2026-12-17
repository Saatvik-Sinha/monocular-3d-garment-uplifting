"""CPU-Only Report Figure Builder (V2).

Slices exact subject rows from the V2 11-row ``report/batch_ablation_grid.png``
using pure PIL and builds:
  - ``report/hero_ablation_grid.png`` (5 hero rows: subject1, subject7, subject9, subject10, subject11)
  - ``report/failure_cases_grid.png`` (3 challenging/failure rows: subject3, subject4, subject6)
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

NUM_TOTAL_SUBJECTS = 11

HERO_ROWS: List[Tuple[int, str, str]] = [
    (0, "subject1", "IoU 0.842 | Pen 0.04%"),
    (6, "subject7", "IoU 0.807 | Pen 0.08%"),
    (8, "subject9", "IoU 0.867 | Pen 0.00%"),
    (9, "subject10", "IoU 0.896 | Pen 0.00%"),
    (10, "subject11", "IoU 0.838 | Pen 0.00%"),
]

FAILURE_ROWS: List[Tuple[int, str, str]] = [
    (2, "subject3", "Jump Pose | IoU 0.429"),
    (3, "subject4", "Jungle+Prof | IoU 0.430"),
    (5, "subject6", "Side Dress | IoU 0.601"),
]


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def _build_stacked_grid(
    source_grid: Image.Image,
    row_specs: Sequence[Tuple[int, str, str]],
    out_path: Path,
    label_w: int = 230,
) -> Path:
    w, h = source_grid.size
    row_h_f = h / float(NUM_TOTAL_SUBJECTS)

    slices: List[Tuple[Image.Image, str, str]] = []
    for row_idx, title, subtitle in row_specs:
        y0 = int(round(row_idx * row_h_f))
        y1 = int(round((row_idx + 1) * row_h_f))
        crop = source_grid.crop((0, y0, w, y1))
        slices.append((crop, title, subtitle))

    total_h = sum(im.height for im, _, _ in slices)
    canvas = Image.new("RGB", (w + label_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    title_font = _load_font(26)
    sub_font = _load_font(16)

    y_cur = 0
    for idx, (crop, title, subtitle) in enumerate(slices):
        canvas.paste(crop, (label_w, y_cur))
        cy = y_cur + crop.height // 2
        draw.text((16, cy - 22), title, fill=(25, 25, 25), font=title_font)
        draw.text((16, cy + 12), subtitle, fill=(85, 85, 85), font=sub_font)
        if idx > 0:
            draw.line([(0, y_cur), (w + label_w, y_cur)], fill=(215, 215, 215), width=2)
        y_cur += crop.height

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_path))
    return out_path


def main() -> None:
    src_path = Path("report/batch_ablation_grid.png")
    if not src_path.is_file():
        raise FileNotFoundError(f"Missing V2 batch gallery: {src_path}")

    grid_img = Image.open(str(src_path)).convert("RGB")
    hero_out = _build_stacked_grid(grid_img, HERO_ROWS, Path("report/hero_ablation_grid.png"))
    fail_out = _build_stacked_grid(grid_img, FAILURE_ROWS, Path("report/failure_cases_grid.png"))

    h_im = Image.open(str(hero_out))
    f_im = Image.open(str(fail_out))
    print(f"Built {hero_out} -> {h_im.size} ({hero_out.stat().st_size / 1e6:.2f} MB)")
    print(f"Built {fail_out} -> {f_im.size} ({fail_out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
