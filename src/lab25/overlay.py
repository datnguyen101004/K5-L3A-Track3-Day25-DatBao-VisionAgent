"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    x1, y1, x2, y2 = (float(v) for v in box)
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    px1 = max(0, min(img_w, int(round(x1 * img_w / 1000.0))))
    py1 = max(0, min(img_h, int(round(y1 * img_h / 1000.0))))
    px2 = max(0, min(img_w, int(round(x2 * img_w / 1000.0))))
    py2 = max(0, min(img_h, int(round(y2 * img_h / 1000.0))))
    return [px1, py1, px2, py2]


def _draw_tagged_box(draw: ImageDraw.ImageDraw, px_box: list[int], color: tuple[int, int, int],
                     label: str, width: int, img_w: int, img_h: int, font) -> None:
    x1, y1, x2, y2 = px_box
    rx2 = min(max(x1, x2), max(0, img_w - 1))
    ry2 = min(max(y1, y2), max(0, img_h - 1))
    draw.rectangle([x1, y1, rx2, ry2], outline=color, width=width)
    tb = draw.textbbox((0, 0), label, font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    pad = 3
    tx = max(0, min(x1, max(0, img_w - tw - 2 * pad)))
    ty = y1 - th - 2 * pad if y1 >= th + 2 * pad else min(y1 + width, max(0, img_h - th - 2 * pad))
    draw.rectangle([tx, ty, tx + tw + 2 * pad, ty + th + 2 * pad], fill=color)
    draw.text((tx + pad, ty + pad), label, fill=(255, 255, 255), font=font)


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    with Image.open(image_path) as raw:
        im = ImageOps.exif_transpose(raw).convert("RGB")
    w, h = im.size
    lw = max(3, min(w, h) // 200)
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default()

    if gold_box is not None:
        _draw_tagged_box(draw, norm1000_to_pixels(gold_box, w, h), GOLD_COLOR, "GOLD", lw, w, h, font)
    if pred_box is not None:
        _draw_tagged_box(draw, norm1000_to_pixels(pred_box, w, h), PRED_COLOR, "PRED", lw, w, h, font)

    if caption:
        tb = draw.textbbox((0, 0), caption, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pad = 4
        draw.rectangle([0, 0, min(w, tw + 2 * pad), min(h, th + 2 * pad)], fill=(0, 0, 0))
        draw.text((pad, pad), caption, fill=(255, 255, 255), font=font)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path, format="PNG")
    return out_path
