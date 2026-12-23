"""Frames from a video file or from a folder of numbered images.

The line layer assumes products move towards larger x, so `rotate` turns the picture (90, 180 or 270 degrees clockwise)
when the camera is mounted the other way. `stride` keeps every n-th frame, which is the knob for a camera that records
much faster than the belt moves.
"""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from .imageio import read_bgr

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv")
_ROTATE = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def frames_from(path: str | Path, rotate: int = 0, stride: int = 1, max_frames: int | None = None) -> Iterator[np.ndarray]:
    """Yield BGR frames in order from a video file or a folder of images (sorted by file name)."""
    if rotate not in _ROTATE:
        raise ValueError("rotate must be 0, 90, 180 or 270")
    if stride < 1:
        raise ValueError("stride must be at least 1")
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{p} does not exist")
    n = 0
    for i, img in enumerate(_raw_frames(p)):
        if i % stride:
            continue
        if _ROTATE[rotate] is not None:
            img = cv2.rotate(img, _ROTATE[rotate])
        yield img
        n += 1
        if max_frames is not None and n >= max_frames:
            return


def _raw_frames(p: Path) -> Iterator[np.ndarray]:
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_SUFFIXES)
        if not files:
            raise FileNotFoundError(f"no images ({', '.join(IMAGE_SUFFIXES)}) in {p}")
        for f in files:
            yield read_bgr(f)
        return
    if p.suffix.lower() not in VIDEO_SUFFIXES:
        raise ValueError(f"{p.name}: expected a video ({', '.join(VIDEO_SUFFIXES)}) or a folder of images")
    # OpenCV's video reader cannot open non-ASCII paths on Windows: read from an ASCII-named copy in that case
    tmp = None
    src = p
    if not str(p).isascii():
        tmp = tempfile.TemporaryDirectory()
        src = Path(tmp.name) / ("video" + p.suffix.lower())
        shutil.copyfile(p, src)
    try:
        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            raise OSError(f"cannot open video {p}")
        try:
            while True:
                ok, img = cap.read()
                if not ok:
                    break
                yield img
        finally:
            cap.release()
    finally:
        if tmp is not None:
            tmp.cleanup()
