"""Find products in a frame and cut out normalised crops.

Products are separated from the belt by chromaticity, (R - B) / (R + B): warm product vs cool grey belt. The ratio is
unchanged by a global illumination gain, which is why a fixed threshold survives lighting drift. This is a stand-in
for whatever a real line uses (a trigger sensor, a backlight, a line-scan camera); the rest of the system only needs
"a centroid and a mask per product".
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

CHROMA_THRESHOLD = 0.15
MIN_AREA, MAX_AREA = 900, 7000
CROP = 96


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


def detect_items(frame_bgr: np.ndarray) -> tuple[list[Detection], np.ndarray]:
    """Returns detections and the label image (0 = belt). Holes inside products are filled."""
    m = (chromaticity(frame_bgr) > CHROMA_THRESHOLD).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    labels = np.zeros(m.shape, np.int32)
    dets: list[Detection] = []
    h, w = m.shape
    for c in contours:
        area = cv2.contourArea(c)
        if not MIN_AREA * 0.25 <= area <= MAX_AREA:
            continue
        lab = len(dets) + 1
        cv2.drawContours(labels, [c], -1, lab, thickness=cv2.FILLED)
        x, y, bw, bh = cv2.boundingRect(c)
        touches = x <= 0 or y <= 0 or x + bw >= w or y + bh >= h
        if area < MIN_AREA and not touches:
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
