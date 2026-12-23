"""Find products in a frame and cut out normalised crops.

Two ways to separate products from the belt, chosen in `SegmentConfig.method`:

  "chroma"       chromaticity (R - B) / (R + B) above a threshold: a warm product on a cool belt. The ratio is unchanged
                 by a global illumination gain, so a fixed threshold survives lighting drift. This is the default and
                 what the simulated line uses.
  "belt_colour"  distance of each pixel from the belt colour (the per-channel median of the frame, so the belt must
                 cover more than half of it) above `colour_distance`: any product whose colour differs from the belt,
                 whatever the colours are. Not gain-invariant: a big change of lighting needs a new threshold.

Either is a stand-in for whatever a real line uses (a trigger sensor, a backlight, a line-scan camera); the rest of the
system only needs "a centroid and a mask per product". Sizes are in pixels of the frame the system is given.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

CHROMA_THRESHOLD = 0.15
MIN_AREA, MAX_AREA = 900, 7000
CROP = 96
METHODS = ("chroma", "belt_colour")


@dataclass(frozen=True)
class SegmentConfig:
    method: str = "chroma"
    chroma_threshold: float = CHROMA_THRESHOLD      # "chroma": (R - B) / (R + B) above this is product
    colour_distance: float = 40.0                   # "belt_colour": BGR distance from the belt colour above this is product
    min_area: int = MIN_AREA                        # smallest product, px (smaller blobs that touch no border are ignored)
    max_area: int = MAX_AREA                        # largest single product, px (bigger blobs are ignored)
    crop: int = CROP                                # side of the square crop handed to the detector; multiple of 8

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"segment.method must be one of {METHODS}, got {self.method!r}")
        if self.crop % 8 or self.crop < 32:
            raise ValueError("segment.crop must be a multiple of 8 and at least 32")
        if not 0 < self.min_area < self.max_area:
            raise ValueError("segment.min_area must be positive and smaller than segment.max_area")
        if self.colour_distance <= 0:
            raise ValueError("segment.colour_distance must be positive")


DEFAULT_SEGMENT = SegmentConfig()


@dataclass(frozen=True)
class Detection:
    cx: float
    cy: float
    area: int
    touches_border: bool
    label: int                      # connected-component label in the mask returned with the detections


def chromaticity(frame_bgr: np.ndarray) -> np.ndarray:
    f = frame_bgr.astype(np.float32)
    return (f[:, :, 2] - f[:, :, 0]) / (f[:, :, 2] + f[:, :, 0] + 1e-3)


def belt_colour_distance(frame_bgr: np.ndarray) -> np.ndarray:
    """Per-pixel distance from the frame's median colour, on a lightly blurred frame (belt texture is noise here)."""
    f = cv2.GaussianBlur(frame_bgr, (5, 5), 0).astype(np.float32)
    belt = np.median(f[::4, ::4].reshape(-1, 3), axis=0)
    return np.linalg.norm(f - belt[None, None, :], axis=2)


def product_mask(frame_bgr: np.ndarray, cfg: SegmentConfig) -> np.ndarray:
    if cfg.method == "belt_colour":
        return (belt_colour_distance(frame_bgr) > cfg.colour_distance).astype(np.uint8)
    return (chromaticity(frame_bgr) > cfg.chroma_threshold).astype(np.uint8)


def detect_items(frame_bgr: np.ndarray, cfg: SegmentConfig | None = None) -> tuple[list[Detection], np.ndarray]:
    """Returns detections and the label image (0 = belt). Holes inside products are filled."""
    cfg = cfg or DEFAULT_SEGMENT
    min_area, max_area = cfg.min_area, cfg.max_area
    m = product_mask(frame_bgr, cfg)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    labels = np.zeros(m.shape, np.int32)
    dets: list[Detection] = []
    h, w = m.shape
    for c in contours:
        area = cv2.contourArea(c)
        if not min_area * 0.25 <= area <= max_area:
            continue
        lab = len(dets) + 1
        cv2.drawContours(labels, [c], -1, lab, thickness=cv2.FILLED)
        x, y, bw, bh = cv2.boundingRect(c)
        touches = x <= 0 or y <= 0 or x + bw >= w or y + bh >= h
        if area < min_area and not touches:
            labels[labels == lab] = 0
            continue
        mom = cv2.moments(c)
        if mom["m00"] <= 0:
            continue
        dets.append(Detection(mom["m10"] / mom["m00"], mom["m01"] / mom["m00"], int(area), touches, lab))
    return dets, labels


def belt_level(frame_bgr: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Per-channel median of belt pixels (everything not near a product): the frame's illumination reference."""
    near = cv2.dilate((labels > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    belt = frame_bgr[::4, ::4][~near[::4, ::4]]
    if len(belt) < 200:
        belt = frame_bgr[::4, ::4].reshape(-1, 3)
    return np.median(belt, axis=0).astype(np.float32)


def extract_crop(frame_bgr: np.ndarray, labels: np.ndarray, det: Detection, ref_level: np.ndarray | None,
                 level: np.ndarray | None, size: int = CROP) -> tuple[np.ndarray, np.ndarray]:
    """Crop centred on the detection. Returns (BGR float32 crop, bool mask of the product). When both belt levels are
    given the crop is divided by the frame's belt level and multiplied by the reference one (flat-field gain)."""
    half = size // 2
    cx, cy = int(round(det.cx)), int(round(det.cy))
    pad = half + 2
    padded = cv2.copyMakeBorder(frame_bgr, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    pl = cv2.copyMakeBorder((labels == det.label).astype(np.uint8), pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    y0, x0 = cy + pad - half, cx + pad - half
    crop = padded[y0:y0 + size, x0:x0 + size].astype(np.float32)
    mask = pl[y0:y0 + size, x0:x0 + size] > 0
    if ref_level is not None and level is not None:
        crop = np.clip(crop * (ref_level / np.maximum(level, 1.0))[None, None, :], 0, 255)
    return crop, mask
