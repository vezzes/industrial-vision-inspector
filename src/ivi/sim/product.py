"""Procedural product renderer: a cheese euro-block (a flat rectangular block, top view) with injectable defects.

Everything here is synthetic. It exists so the line (segmentation, tracking, scoring, rejection) can be run and
tested end to end without a plant and without a licensed dataset. Results obtained on it describe the software,
not real inspection performance. Swapping the product means rewriting this one file; nothing downstream knows
what the product is.

Simplifications, stated so nobody mistakes the renderer for a packaging model: the block is seen from above at a
low resolution (about 80 x 42 px, a real euro-block is roughly 40 x 20 cm), its film is only suggested by a few faint
wrinkles that count as NORMAL, and there is no label, glare, vacuum shrink or condensation.

Normal variation (what a good block may look like): size, ripeness tint, edge rounding, film wrinkles, a few small
eyes. Defects: mould, crack, chipped corner or edge, blow-hole (an eye far too large), discolouration, foreign object.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

PATCH = 96                      # canvas size of one rendered product (px)
LENGTH = 80.0                   # nominal block length along the belt (px)
HALF_L, HALF_W = 39.5, 21.0     # nominal half length / half width (px)
R_EQ = 33.0                     # radius of a circle with the same area: defect sizes are scaled by it
ORIENTATION_JITTER_DEG = 10.0   # blocks sit roughly along the belt; this is their skew
DEFECT_TYPES = ("mold", "crack", "chip", "blowhole", "discoloration", "foreign")


@dataclass(frozen=True)
class Defect:
    kind: str
    severity: float             # 0.1 (barely visible) .. 1.0 (obvious)


@dataclass
class RenderedProduct:
    bgr: np.ndarray             # (PATCH, PATCH, 3) float32, 0..255
    alpha: np.ndarray           # (PATCH, PATCH) float32 0..1, product silhouette
    defect_mask: np.ndarray     # (PATCH, PATCH) bool, pixels altered by the defect (empty when good)
    defect: Defect | None


def sample_angle(rng: np.random.Generator) -> float:
    """Orientation of a block on the belt: roughly along it (either end first), with a small skew."""
    return float(rng.uniform(-ORIENTATION_JITTER_DEG, ORIENTATION_JITTER_DEG) + (180.0 if rng.random() < 0.5 else 0.0))


def _smooth_noise(rng: np.random.Generator, size: int, sigma: float) -> np.ndarray:
    n = rng.standard_normal((size, size)).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), sigma)
    return n / (n.std() + 1e-6)


def _grid(size: int) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    c = (size - 1) / 2.0
    return xx - c, yy - c


def _soft_disc(x: np.ndarray, y: np.ndarray, cx: float, cy: float, r: float, edge: float = 1.0) -> np.ndarray:
    d = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    return np.clip((r - d) / edge + 0.5, 0.0, 1.0).astype(np.float32)


def _gauss(x: np.ndarray, y: np.ndarray, cx: float, cy: float, sigma: float) -> np.ndarray:
    return np.exp(-(((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma ** 2))).astype(np.float32)


def _inside(rng: np.random.Generator, a: float, b: float, frac: float) -> tuple[float, float]:
    """A point uniformly inside the rectangle of half-sizes (a, b) shrunk by `frac`."""
    return float(rng.uniform(-a, a) * frac), float(rng.uniform(-b, b) * frac)


def _rounded_rect_sdf(x: np.ndarray, y: np.ndarray, a: float, b: float, r: float) -> np.ndarray:
    """Signed distance to a rounded rectangle: negative inside."""
    qx, qy = np.abs(x) - (a - r), np.abs(y) - (b - r)
    outside = np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2)
    return outside + np.minimum(np.maximum(qx, qy), 0) - r


def render_product(rng: np.random.Generator, defect: Defect | None = None) -> RenderedProduct:
    x, y = _grid(PATCH)
    a = HALF_L * float(rng.uniform(0.96, 1.04))
    b = HALF_W * float(rng.uniform(0.95, 1.05))
    corner = float(rng.uniform(4.0, 6.5))
    sdf = _rounded_rect_sdf(x, y, a, b, corner)
    alpha = np.clip(0.5 - sdf / 1.2, 0.0, 1.0).astype(np.float32)
    inner = np.clip(-sdf, 0, None)                                              # distance from the edge, inside

    # ripeness tint: pale young cheese .. golden aged cheese (BGR)
    t = float(rng.uniform(0, 1))
    face = (1 - t) * np.array([112.0, 208.0, 242.0], np.float32) + t * np.array([72.0, 172.0, 234.0], np.float32)
    img = np.tile(face, (PATCH, PATCH, 1))

    edge = 1.0 - 0.10 * np.exp(-inner / 3.0) - 0.05 * (1 - np.clip(inner / 12.0, 0, 1))      # pressed, rounded edge
    mottle = 1.0 + 0.04 * _smooth_noise(rng, PATCH, 10.0) + 0.022 * _smooth_noise(rng, PATCH, 2.5)
    grain = 1.0 + 0.02 * rng.standard_normal((PATCH, PATCH)).astype(np.float32)
    img = img * (edge * mottle * grain)[:, :, None]

    # film wrinkles: faint light line with a faint dark companion. Normal, and low in contrast on purpose.
    wr = np.zeros((PATCH, PATCH), np.uint8)
    for _ in range(int(rng.integers(2, 7))):
        cx, cy = _inside(rng, a, b, 0.8)
        ang, ln = float(rng.uniform(0, np.pi)), float(rng.uniform(14, 40))
        bend = float(rng.uniform(-5, 5))
        p0 = np.array([cx - ln / 2 * np.cos(ang), cy - ln / 2 * np.sin(ang)])
        p2 = np.array([cx + ln / 2 * np.cos(ang), cy + ln / 2 * np.sin(ang)])
        p1 = (p0 + p2) / 2 + bend * np.array([-np.sin(ang), np.cos(ang)])
        pts = np.array([(1 - s) ** 2 * p0 + 2 * s * (1 - s) * p1 + s ** 2 * p2 for s in np.linspace(0, 1, 12)])
        pts = (pts + (PATCH - 1) / 2).round().astype(np.int32)
        cv2.polylines(wr, [pts], False, 255, 1, cv2.LINE_AA)
    wr_f = cv2.GaussianBlur(wr.astype(np.float32) / 255.0, (0, 0), 0.9)
    shadow = np.roll(wr_f, 2, axis=0)
    img = img * (1 + 0.09 * wr_f - 0.06 * shadow)[:, :, None]

    for _ in range(int(rng.integers(0, 5))):                                    # small round eyes: normal for this type
        cx, cy = _inside(rng, a, b, 0.82)
        r = float(rng.uniform(1.3, 2.6))
        hole = _soft_disc(x, y, cx, cy, r)
        ring = _soft_disc(x, y, cx, cy, r + 1.4) - hole
        img = img * (1 - 0.32 * hole)[:, :, None] + 9.0 * ring[:, :, None]

    defect_mask = np.zeros((PATCH, PATCH), dtype=bool)
    if defect is not None:
        img, alpha, defect_mask = _apply_defect(rng, defect, img, alpha, x, y, a, b)
    return RenderedProduct(np.clip(img, 0, 255).astype(np.float32), alpha, defect_mask, defect)


def _boundary_point(rng: np.random.Generator, a: float, b: float) -> tuple[float, float]:
    """A point on the block outline: mostly corners (where blocks really get knocked), sometimes along an edge."""
    if rng.random() < 0.6:
        return float(rng.choice([-1, 1]) * (a - 2.0)), float(rng.choice([-1, 1]) * (b - 2.0))
    if rng.random() < 0.65:
        return float(rng.uniform(-0.8, 0.8) * a), float(rng.choice([-1, 1]) * b)
    return float(rng.choice([-1, 1]) * a), float(rng.uniform(-0.7, 0.7) * b)


def _apply_defect(rng, defect: Defect, img, alpha, x, y, a, b):
    s = float(np.clip(defect.severity, 0.0, 1.0))
    mask = np.zeros_like(alpha)
    on_block = alpha > 0.3
    if defect.kind == "mold":
        cx, cy = _inside(rng, a, b, 0.7)
        spread = R_EQ * (0.10 + 0.15 * s)
        colour = np.array(rng.choice([[150, 165, 105], [160, 150, 120], [120, 150, 95]]), np.float32)
        halo = _gauss(x, y, cx, cy, spread * 0.9)
        cover = np.zeros_like(alpha)
        for _ in range(int(14 + 36 * s)):
            ang, rr = rng.uniform(0, 2 * np.pi), spread * np.sqrt(rng.uniform())
            cover = np.maximum(cover, _soft_disc(x, y, cx + rr * np.cos(ang), cy + rr * np.sin(ang),
                                                 float(rng.uniform(0.9, 2.0))))
        cover = np.clip(cover * (0.55 + 0.4 * s) + 0.25 * s * halo, 0, 1) * on_block
        img = img * (1 - cover)[:, :, None] + colour[None, None, :] * cover[:, :, None]
        mask = np.maximum(cover > 0.3, halo > 0.5).astype(np.float32)
    elif defect.kind == "crack":
        canvas = np.zeros((PATCH, PATCH), np.uint8)
        cx, cy = _inside(rng, a, b, 0.6)
        cx, cy = cx + (PATCH - 1) / 2, cy + (PATCH - 1) / 2
        heading = float(rng.uniform(0, 2 * np.pi))
        pts = [(cx, cy)]
        for _ in range(int(rng.integers(6, 10))):
            heading += rng.uniform(-0.45, 0.45)
            step = R_EQ * (0.45 + 0.5 * s) / 7
            cx, cy = cx + step * np.cos(heading), cy + step * np.sin(heading)
            pts.append((cx, cy))
        cv2.polylines(canvas, [np.array(pts, np.float32).round().astype(np.int32)], False, 255,
                      thickness=1 + int(round(1.6 * s)), lineType=cv2.LINE_AA)
        mask = cv2.GaussianBlur(canvas.astype(np.float32) / 255.0, (0, 0), 0.7) * on_block
        img = img * (1 - (0.30 + 0.50 * s) * mask)[:, :, None]
    elif defect.kind == "chip":
        bx, by = _boundary_point(rng, a, b)
        bite = _soft_disc(x, y, bx, by, R_EQ * (0.13 + 0.19 * s))
        mask = bite * (alpha > 0.5)
        alpha = alpha * (1 - bite)
        return img, alpha, mask > 0.25                       # the removed material is the defect, not what remains
    elif defect.kind == "blowhole":
        cx, cy = _inside(rng, a, b, 0.6)
        r = R_EQ * (0.07 + 0.10 * s)
        hole = _soft_disc(x, y, cx, cy, r)
        rim = np.clip(_soft_disc(x, y, cx, cy, r + 2.2) - hole, 0, 1)
        core = _gauss(x, y, cx, cy, r * 0.6)
        img = img * (1 - hole * (0.50 + 0.30 * core))[:, :, None] + 14.0 * rim[:, :, None]
        mask = hole
    elif defect.kind == "discoloration":
        cx, cy = _inside(rng, a, b, 0.55)
        g = _gauss(x, y, cx, cy, R_EQ * (0.20 + 0.12 * s))
        target = np.array([185.0, 220.0, 238.0], np.float32)                   # paler, chalky
        k = (0.30 + 0.40 * s) * g
        img = img * (1 - k)[:, :, None] + target[None, None, :] * k[:, :, None]
        mask = (g > 0.4).astype(np.float32)
    elif defect.kind == "foreign":
        cx, cy = _inside(rng, a, b, 0.68)
        if rng.random() < 0.5:                                                 # a hair / fibre
            canvas = np.zeros((PATCH, PATCH), np.uint8)
            ang = rng.uniform(0, np.pi)
            ln = 6 + 8 * s
            c0 = (PATCH - 1) / 2
            p0 = (cx + c0 - ln * np.cos(ang) / 2, cy + c0 - ln * np.sin(ang) / 2)
            p1 = (cx + c0 + ln * np.cos(ang) / 2, cy + c0 + ln * np.sin(ang) / 2)
            cv2.line(canvas, tuple(int(round(v)) for v in p0), tuple(int(round(v)) for v in p1), 255, 1, cv2.LINE_AA)
            mask = np.clip(cv2.GaussianBlur(canvas.astype(np.float32) / 255.0, (0, 0), 0.6) * 1.8, 0, 1)
            colour = np.array([35, 40, 50], np.float32)
        else:                                                                  # a piece of plastic or metal
            mask = _soft_disc(x, y, cx, cy, 2.0 + 3.2 * s)
            colour = np.array(rng.choice([[200, 120, 30], [215, 215, 220]]), np.float32)
        mask = mask * on_block
        img = img * (1 - mask)[:, :, None] + colour[None, None, :] * mask[:, :, None]
    else:
        raise ValueError(f"unknown defect kind {defect.kind!r}")
    return img, alpha, (mask > 0.25) & on_block
