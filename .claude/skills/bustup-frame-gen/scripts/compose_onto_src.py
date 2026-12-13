"""Build bustup animation frames by pasting only the changed eye/mouth area of
image_gen edits onto the original bust-up, so every frame shares the exact
same hair, clothes and background.

Usage: python compose_onto_src.py <expr_dir> [<expr_dir> ...]
Each dir has src.png, eyes_closed.png, mouth_half.png, mouth_open.png.
Writes frame_base/blink/half/open/blinkhalf.png into the dir.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def _change_boxes(src: np.ndarray, var: np.ndarray) -> list[tuple[float, int, int, int, int]]:
    """Connected areas where the edit really changed the face, strongest first.

    Returns (strength, top, bottom, left, right) boxes inside the face area.
    """
    from scipy import ndimage

    h, w = src.shape[:2]
    diff = np.abs(var.astype(np.int16) - src.astype(np.int16)).mean(axis=2).astype(np.float32)
    diff = ndimage.gaussian_filter(diff, 5)
    y0, y1, x0, x1 = int(h * 0.04), int(h * 0.48), int(w * 0.22), int(w * 0.78)
    roi = diff[y0:y1, x0:x1]
    thr = max(14.0, float(roi.max()) * 0.35)
    labels, n = ndimage.label(roi > thr)
    boxes = []
    for i, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        strength = float(roi[sl][labels[sl] == i].sum())
        boxes.append((strength, sl[0].start + y0, sl[0].stop + y0, sl[1].start + x0, sl[1].stop + x0))
    boxes.sort(reverse=True)
    return boxes


def _mask_from(boxes, size: tuple[int, int], margin: int = 16) -> Image.Image:
    w, h = size
    mask = Image.new("L", (w, h), 0)
    for _, top, bottom, left, right in boxes:
        box = Image.new("L", (right - left + 2 * margin, bottom - top + 2 * margin), 255)
        mask.paste(box, (left - margin, top - margin))
    return mask.filter(ImageFilter.GaussianBlur(margin / 2))


def _region_mask(src: np.ndarray, var: np.ndarray, kind: str) -> Image.Image:
    boxes = _change_boxes(src, var)
    if boxes and kind == "eyes" and (boxes[0][2] - boxes[0][1]) * (boxes[0][4] - boxes[0][3]) < 1500:
        boxes = []  # only hair noise: the eyes were already closed in the source
    if not boxes:
        if kind == "eyes":
            # Smiles drawn with closed eyes already look like a blink: keep the source eyes.
            return Image.new("L", (src.shape[1], src.shape[0]), 0)
        raise SystemExit(f"no change found for {kind}")
    h, w = src.shape[:2]
    if kind == "mouth":
        picked = boxes[:1]
    else:
        # Both eyes (heads may be tilted, glasses may split an eye): every strong area, up to three.
        picked = [b for b in boxes[:3] if b[0] >= boxes[0][0] * 0.15]
        # A closed eye is a thin line; the open eye in the source is taller. Grow each box
        # to the tallest eye (at least 7 % of the height), mostly upward, so the open eye is covered.
        tall = max(max(b[2] - b[1] for b in picked), int(h * 0.07))
        grown = []
        for strength, top, bottom, left, right in picked:
            extra = tall - (bottom - top)
            if extra > 0:
                top -= int(extra * 0.7)
                bottom += extra - int(extra * 0.7)
            grown.append((strength, max(0, top), min(h, bottom), left, right))
        picked = grown
    return _mask_from(picked, (w, h))


def build(d: Path) -> None:
    src_img = Image.open(d / "src.png").convert("RGBA")
    size = src_img.size
    src = np.asarray(src_img.convert("RGB"))
    var = {n: Image.open(d / f"{n}.png").convert("RGBA").resize(size, Image.LANCZOS) for n in ("eyes_closed", "mouth_half", "mouth_open")}
    arr = {n: np.asarray(v.convert("RGB")) for n, v in var.items()}
    eye_mask = _region_mask(src, arr["eyes_closed"], "eyes")
    half_mask = _region_mask(src, arr["mouth_half"], "mouth")
    open_mask = _region_mask(src, arr["mouth_open"], "mouth")

    def paste(base: Image.Image, layer: Image.Image, mask: Image.Image) -> Image.Image:
        out = base.copy()
        out.paste(layer, (0, 0), mask)
        return out

    frames = {
        "frame_base": src_img,
        "frame_blink": paste(src_img, var["eyes_closed"], eye_mask),
        "frame_half": paste(src_img, var["mouth_half"], half_mask),
        "frame_open": paste(src_img, var["mouth_open"], open_mask),
    }
    frames["frame_blinkhalf"] = paste(frames["frame_half"], var["eyes_closed"], eye_mask)
    for name, img in frames.items():
        img.save(d / f"{name}.png")
    # contact sheet of the face area for review
    w, h = size
    crop = (int(w * 0.28), int(h * 0.08), int(w * 0.72), int(h * 0.36))
    tiles = [frames[n].crop(crop).resize((240, int(240 * (crop[3] - crop[1]) / (crop[2] - crop[0])))) for n in frames]
    sheet = Image.new("RGBA", (240 * len(tiles), tiles[0].height), "white")
    for i, t in enumerate(tiles):
        sheet.paste(t, (240 * i, 0))
    sheet.save(d / "review.png")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        build(Path(arg))
        print("ok", arg)
