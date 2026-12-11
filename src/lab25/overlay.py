"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    if box is None or len(box) != 4: raise ValueError("box must have four coordinates")
    x1,y1,x2,y2=box
    return [round(x1*img_w/1000), round(y1*img_h/1000), round(x2*img_w/1000), round(y2*img_h/1000)]


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    image_path, out_path = Path(image_path), Path(out_path)
    with Image.open(image_path) as src:
        im = ImageOps.exif_transpose(src).convert("RGB")
    draw = ImageDraw.Draw(im)
    w, h = im.size
    width = max(3, min(w, h) // 250)
    font = ImageFont.load_default(size=max(14, min(w, h) // 30))
    for box, color, label in ((gold_box, GOLD_COLOR, "GOLD"), (pred_box, PRED_COLOR, "PRED")):
        if box is None:
            continue
        xy = norm1000_to_pixels(box, w, h)
        draw.rectangle(xy, outline=color, width=width)
        tb = draw.textbbox((0, 0), label, font=font)
        ty = xy[1] - (tb[3] - tb[1]) - width - 4
        if ty < 0:  # không đủ chỗ phía trên box -> in bên trong box
            ty = xy[1] + width + 2
        draw.text((xy[0] + width, ty), label, font=font, fill=color, stroke_width=2, stroke_fill=(0, 0, 0))
    if caption:
        bb = draw.textbbox((6, 6), caption, font=font)
        draw.rectangle((0, 0, bb[2] + 6, bb[3] + 6), fill=(0, 0, 0))
        draw.text((6, 6), caption, font=font, fill=(255, 255, 255))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path, format="PNG")
    return out_path
