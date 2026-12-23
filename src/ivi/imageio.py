"""Image reading and writing that works with any file name.

`cv2.imread` / `cv2.imwrite` cannot open paths with non-ASCII characters on Windows (a folder called "Desktop/<name in
Cyrillic>" makes `imread` return None and `imwrite` return False, without an error). Reading the bytes with NumPy and decoding
them in memory avoids the problem on every platform.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_bgr(path: str | Path) -> np.ndarray:
    """Read an image as uint8 BGR (H, W, 3). Greyscale, palette and 16-bit files are converted."""
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
    except OSError as e:
        raise OSError(f"cannot read {path}: {e}") from e
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
    if img is None:
        raise OSError(f"cannot read {path}: not an image file OpenCV can decode")
    return img


def read_gray(path: str | Path) -> np.ndarray:
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE) if buf.size else None
    if img is None:
        raise OSError(f"cannot read {path}: not an image file OpenCV can decode")
    return img


def write_image(path: str | Path, img: np.ndarray) -> None:
    """Write an image; the format comes from the file suffix (.png when there is none). Creates the folder."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ok, enc = cv2.imencode(p.suffix or ".png", img)
    if not ok:
        raise OSError(f"cannot encode {p}")
    enc.tofile(str(p))
