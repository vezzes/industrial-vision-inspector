"""Conveyor-belt video simulator with ground truth.

Products are rendered once (`render_product`), spawned at the left edge, carried right at the belt speed and
composited onto a scrolling belt texture frame by frame. Per-frame global illumination, sensor noise, motion blur
and belt-speed jitter are applied. Ground truth (item id, centre, defect kind, severity, defect mask) is returned
with every frame so tracking, scoring and reject timing can all be scored.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, field

import cv2
import numpy as np

from .product import DEFECT_TYPES, LENGTH, PATCH, Defect, RenderedProduct, render_product, sample_angle

FRAME_W, FRAME_H = 640, 240


@dataclass
class ConveyorConfig:
    seed: int = 0
    defect_rate: float = 0.15
    severity_range: tuple[float, float] = (0.1, 1.0)
    defect_kinds: tuple[str, ...] = DEFECT_TYPES
    speed_px_per_frame: float = 6.0
    speed_jitter: float = 0.03                # relative std of the per-frame belt speed
    min_gap_px: float = 40.0                  # free belt between two products along the belt (edge to edge)
    mean_extra_gap_px: float = 60.0
    lane_half_width: float = 55.0             # products wander this far from the belt centre line
    gain: float = 1.0                         # mean illumination gain
    gain_wobble: float = 0.0                  # relative amplitude of a slow illumination oscillation
    gain_period_frames: float = 900.0
    noise_sigma: float = 2.0                  # sensor noise (0..255 scale)
    blur_px: int = 3                          # motion-blur kernel length along the belt


@dataclass
class ItemTruth:
    item_id: int
    x: float
    y: float
    defect: Defect | None
    defect_mask_frame: np.ndarray | None = None   # bool, full-frame, only when requested


@dataclass
class FrameTruth:
    index: int
    items: list[ItemTruth] = field(default_factory=list)
    gain: float = 1.0
    belt_speed: float = 0.0


@dataclass
class _Item:
    item_id: int
    x: float
    y: float
    product: RenderedProduct


def _wrap_blur(a: np.ndarray, sigma_x: float, sigma_y: float) -> np.ndarray:
    """Gaussian blur that wraps around horizontally, so the belt texture tiles without a seam when it scrolls."""
    pad = int(4 * sigma_x)
    wrapped = np.pad(a, ((0, 0), (pad, pad)), mode="wrap")
    return cv2.GaussianBlur(wrapped, (0, 0), sigmaX=sigma_x, sigmaY=sigma_y)[:, pad:-pad]


def make_belt_texture(rng: np.random.Generator, w: int = FRAME_W, h: int = FRAME_H) -> np.ndarray:
    base = np.array([150.0, 108.0, 64.0], dtype=np.float32)            # BGR blue food-grade belt
    tex = np.tile(base, (h, w, 1))
    low = _wrap_blur(rng.standard_normal((h, w)).astype(np.float32), 14, 14)
    tex *= (1 + 0.05 * low / (low.std() + 1e-6))[:, :, None]
    streak = _wrap_blur(rng.standard_normal((h, w)).astype(np.float32), 40, 1.2)
    tex *= (1 + 0.035 * streak / (streak.std() + 1e-6))[:, :, None]
    tex *= (1 + 0.02 * rng.standard_normal((h, w)).astype(np.float32))[:, :, None]
    return tex


class Conveyor:
    def __init__(self, cfg: ConveyorConfig | None = None):
        self.cfg = cfg or ConveyorConfig()
        c = self.cfg
        self.rng = np.random.default_rng(c.seed)
        self.belt = make_belt_texture(np.random.default_rng(c.seed + 1))
        self._items: list[_Item] = []
        self._next_id = 0
        self._next_spawn_x = -PATCH / 2.0
        self._offset = 0.0
        self.frame_index = 0
        self._blur_kernel = np.full((1, max(c.blur_px, 1)), 1.0 / max(c.blur_px, 1), np.float32)
        self.item_truth: dict[int, Defect | None] = {}

    def _spawn(self) -> None:
        c = self.cfg
        defect = None
        if self.rng.random() < c.defect_rate:
            defect = Defect(str(self.rng.choice(c.defect_kinds)), float(self.rng.uniform(*c.severity_range)))
        prod = render_product(self.rng, defect)
        y = FRAME_H / 2 + float(self.rng.uniform(-c.lane_half_width, c.lane_half_width))
        item = _Item(self._next_id, self._next_spawn_x, y, prod)
        # orient the rendered product once; products do not rotate on a belt
        ang = sample_angle(self.rng)
        m = cv2.getRotationMatrix2D(((PATCH - 1) / 2, (PATCH - 1) / 2), ang, 1.0)
        item.product = RenderedProduct(
            cv2.warpAffine(prod.bgr, m, (PATCH, PATCH), flags=cv2.INTER_LINEAR),
            cv2.warpAffine(prod.alpha, m, (PATCH, PATCH), flags=cv2.INTER_LINEAR),
            cv2.warpAffine(prod.defect_mask.astype(np.uint8), m, (PATCH, PATCH), flags=cv2.INTER_NEAREST) > 0,
            defect,
        )
        self.item_truth[item.item_id] = defect
        self._items.append(item)
        self._next_id += 1
        gap = c.min_gap_px + float(self.rng.exponential(c.mean_extra_gap_px))
        self._next_spawn_x -= LENGTH + gap            # centre to centre = block length + free belt; spawned off-screen

    def _gain(self) -> float:
        c = self.cfg
        return c.gain * (1.0 + c.gain_wobble * math.sin(2 * math.pi * self.frame_index / c.gain_period_frames))

    def frames(self, n_frames: int, with_masks: bool = False) -> Iterator[tuple[np.ndarray, FrameTruth]]:
        c = self.cfg
        for _ in range(n_frames):
            speed = c.speed_px_per_frame * (1 + c.speed_jitter * float(self.rng.standard_normal()))
            self._offset = (self._offset + speed) % FRAME_W
            for it in self._items:
                it.x += speed
            self._next_spawn_x += speed
            while self._next_spawn_x > -PATCH / 2.0:
                self._spawn()
            self._items = [it for it in self._items if it.x - PATCH / 2 < FRAME_W]

            frame = np.roll(self.belt, int(self._offset), axis=1).copy()
            truth = FrameTruth(self.frame_index, gain=self._gain(), belt_speed=speed)
            for it in self._items:
                x0, y0 = int(round(it.x - (PATCH - 1) / 2)), int(round(it.y - (PATCH - 1) / 2))
                ix0, iy0 = max(x0, 0), max(y0, 0)
                ix1, iy1 = min(x0 + PATCH, FRAME_W), min(y0 + PATCH, FRAME_H)
                if ix1 <= ix0 or iy1 <= iy0:
                    continue
                sx, sy = ix0 - x0, iy0 - y0
                a = it.product.alpha[sy:sy + (iy1 - iy0), sx:sx + (ix1 - ix0), None]
                src = it.product.bgr[sy:sy + (iy1 - iy0), sx:sx + (ix1 - ix0)]
                frame[iy0:iy1, ix0:ix1] = frame[iy0:iy1, ix0:ix1] * (1 - a) + src * a
                dm = None
                if with_masks and it.product.defect is not None:
                    dm = np.zeros((FRAME_H, FRAME_W), bool)
                    dm[iy0:iy1, ix0:ix1] = it.product.defect_mask[sy:sy + (iy1 - iy0), sx:sx + (ix1 - ix0)]
                truth.items.append(ItemTruth(it.item_id, it.x, it.y, it.product.defect, dm))

            frame = cv2.filter2D(frame, -1, self._blur_kernel) if c.blur_px > 1 else frame
            frame = frame * truth.gain + c.noise_sigma * self.rng.standard_normal(frame.shape).astype(np.float32)
            self.frame_index += 1
            yield np.clip(frame, 0, 255).astype(np.uint8), truth
