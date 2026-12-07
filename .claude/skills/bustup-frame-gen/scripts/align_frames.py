#!/usr/bin/env python3
"""Realistic bust-up frames: paste only the eyes / mouth of the edited variants onto src.

usage: align_frames.py <expr_dir> [...]

Each <expr_dir> has src.png (the static realistic bust-up) and the grok image_edit
variants eyes_closed.png / mouth_half.png / mouth_open.png. Photorealistic edits move
the head and change the framing, so the variants are aligned to src (ECC affine on the
face without the eyes and mouth, then refined per region) and only the eye band or the
mouth is blended into src. Everything else stays pixel-identical to src, so switching
frames cannot jitter.

Writes frame_base.png (= src), frame_blink.png, frame_half.png, frame_open.png,
frame_blinkhalf.png and regions.jpg (boxes drawn on src) into each dir.
An empty file "eyes-only" in a dir keeps the source mouth (blink only); "face.txt" (x,y,w,h)
overrides the face detector.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np


def face_box(img: np.ndarray, d: Path) -> tuple[int, int, int, int]:
    """Face box (x, y, w, h). face.txt "x,y,w,h" in the dir overrides the detector."""
    override = d / "face.txt"
    if override.is_file():
        x, y, w, h = (int(v) for v in override.read_text().split(","))
        return x, y, w, h
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=3, minSize=(img.shape[1] // 7,) * 2)
    assert len(faces), f"{d.name}: no face found — write face.txt (x,y,w,h)"
    # hands and chins also match; the face is the top one among the largest boxes
    big = max(f[2] for f in faces)
    x, y, w, h = min((f for f in faces if f[2] >= 0.75 * big), key=lambda f: f[1])
    return int(x), int(y), int(w), int(h)


def regions(fb: tuple[int, int, int, int]) -> dict[str, tuple[int, int, int, int]]:
    x, y, w, h = fb
    return {
        "eyes": (int(x + 0.08 * w), int(y + 0.24 * h), int(x + 0.92 * w), int(y + 0.56 * h)),
        "mouth": (int(x + 0.26 * w), int(y + 0.66 * h), int(x + 0.74 * w), int(y + 0.94 * h)),
    }


def ecc(template: np.ndarray, image: np.ndarray, warp: np.ndarray, mask: np.ndarray | None, iters: int = 300) -> np.ndarray:
    t = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    i = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-6)
    _, warp = cv2.findTransformECC(t, i, warp.astype(np.float32), cv2.MOTION_AFFINE, crit, mask, 5)
    return warp


def warp_to(var: np.ndarray, warp: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return cv2.warpAffine(var, warp, size, flags=cv2.INTER_CUBIC + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def align_variant(src: np.ndarray, var: np.ndarray, fb, regs) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return var globally aligned to src, plus per-region refined alignments."""
    H, W = src.shape[:2]
    var = cv2.resize(var, (W, H), interpolation=cv2.INTER_CUBIC)
    init = np.eye(2, 3, dtype=np.float32)
    x, y, w, h = fb
    mask = np.zeros((H, W), np.uint8)
    pad = int(0.25 * w)
    mask[max(0, y - pad):min(H, y + h + pad), max(0, x - pad):min(W, x + w + pad)] = 255
    for (a, b, c, d) in regs.values():
        mask[b:d, a:c] = 0
    # coarse at half scale, then full
    half = cv2.resize(src, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    vhalf = cv2.resize(var, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    mhalf = cv2.resize(mask, (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
    w0 = ecc(half, vhalf, init, mhalf)
    w0[:, 2] *= 2
    warp = ecc(src, var, w0, mask)
    glob = warp_to(var, warp, (W, H))
    local = {}
    for name, (a, b, c, d) in regs.items():
        rw, rh = c - a, d - b
        m = int(0.6 * max(rw, rh))
        A, B, C, D = max(0, a - m), max(0, b - m), min(W, c + m), min(H, d + m)
        ring = np.full((D - B, C - A), 255, np.uint8)
        ring[b - B:d - B, a - A:c - A] = 0
        try:
            lw = ecc(src[B:D, A:C], glob[B:D, A:C], np.eye(2, 3, dtype=np.float32), ring)
            patch = warp_to(glob[B:D, A:C], lw, (C - A, D - B))
            out = glob.copy()
            out[B:D, A:C] = patch
            local[name] = out
        except cv2.error as e:
            print("  local refine failed for", name, e)
            local[name] = glob
    return glob, local


def blend(base: np.ndarray, donor: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    a, b, c, d = box
    H, W = base.shape[:2]
    rw, rh = c - a, d - b
    mask = np.zeros((H, W), np.float32)
    cv2.ellipse(mask, ((a + c) // 2, (b + d) // 2), (int(rw * 0.56), int(rh * 0.62)), 0, 0, 360, 1.0, -1)
    k = int(0.18 * min(rw, rh)) | 1
    mask = cv2.GaussianBlur(mask, (k * 2 + 1, k * 2 + 1), k / 2)
    # match colour on a ring around the region so the paste does not show a seam
    ring = np.zeros((H, W), bool)
    m = int(0.3 * max(rw, rh))
    ring[max(0, b - m):min(H, d + m), max(0, a - m):min(W, c + m)] = True
    ring[b:d, a:c] = False
    donor = donor.astype(np.float32)
    shift = base[ring].astype(np.float32).mean(axis=0) - donor[ring].mean(axis=0)
    donor = np.clip(donor + shift, 0, 255)
    out = base.astype(np.float32) * (1 - mask[..., None]) + donor * mask[..., None]
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def region_change(src: np.ndarray, img: np.ndarray, box) -> float:
    a, b, c, d = box
    return float(np.abs(img[b:d, a:c].astype(np.int16) - src[b:d, a:c]).mean())


def classify(src: np.ndarray, aligned: dict, regs) -> dict:
    """Name the variants by what changed: image_edit sometimes saves them under the wrong names."""
    score = {n: (region_change(src, v["eyes"], regs["eyes"]), region_change(src, v["mouth"], regs["mouth"]))
             for n, v in aligned.items()}
    eyes = max(score, key=lambda n: score[n][0] / (score[n][1] + 1))
    rest = sorted((n for n in score if n != eyes), key=lambda n: score[n][1])
    named = {"eyes_closed": eyes, "mouth_half": rest[0], "mouth_open": rest[1]}
    for role, n in named.items():
        e, m = score[n]
        print(f"  {role:<11} <- {n}.png  (eyes {e:.1f} / mouth {m:.1f})")
    return {role: aligned[n] for role, n in named.items()}


def run(d: Path) -> None:
    src = cv2.imread(str(d / "src.png"), cv2.IMREAD_COLOR)
    fb = face_box(src, d)
    regs = regions(fb)
    files = ("eyes_closed", "mouth_half", "mouth_open")
    aligned = {n: align_variant(src, cv2.imread(str(d / f"{n}.png"), cv2.IMREAD_COLOR), fb, regs)[1] for n in files}
    al = classify(src, aligned, regs)
    blink = blend(src, al["eyes_closed"]["eyes"], regs["eyes"])
    if (d / "eyes-only").exists():
        # the mouth is already open (laugh) or a hand covers it: keep the source mouth, blink only
        half, opn, blinkhalf = src, src, blink
    else:
        half = blend(src, al["mouth_half"]["mouth"], regs["mouth"])
        opn = blend(src, al["mouth_open"]["mouth"], regs["mouth"])
        blinkhalf = blend(blink, al["mouth_half"]["mouth"], regs["mouth"])
    for name, img in (("frame_base", src), ("frame_blink", blink), ("frame_half", half),
                      ("frame_open", opn), ("frame_blinkhalf", blinkhalf)):
        cv2.imwrite(str(d / f"{name}.png"), img)
    vis = src.copy()
    x, y, w, h = fb
    cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 200, 0), 3)
    for (a, b, c, e) in regs.values():
        cv2.rectangle(vis, (a, b), (c, e), (0, 0, 255), 3)
    cv2.imwrite(str(d / "regions.jpg"), vis)
    print(d.name, "face", fb, regs)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        run(Path(arg))
