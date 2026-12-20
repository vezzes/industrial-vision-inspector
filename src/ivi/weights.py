"""Pretrained backbone weights: ImageNet ResNet-18 from the imgclsmob release (a GitHub release asset).

The usual torchvision/timm weight hosts are not always reachable (corporate proxies, sandboxes). A GitHub release
asset usually is, and the file is pinned by SHA-256 so a changed or corrupted download is refused.
"""

from __future__ import annotations

import hashlib
import io
import os
import urllib.request
import zipfile
from pathlib import Path

URL = "https://github.com/osmr/imgclsmob/releases/download/v0.0.478/resnet18-0896-77a56f15.pth.zip"
MEMBER = "resnet18-0896-77a56f15.pth"
SHA256 = "7cca0a88d2449e9a7574a63122b50f6ba38a8519f9d3aaac7b24f52892693e62"


def cache_dir() -> Path:
    return Path(os.environ.get("IVI_CACHE", Path.home() / ".cache" / "ivi"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_resnet18(directory: Path | None = None) -> Path:
    """Return the path of the verified weights file, downloading it on first use."""
    d = Path(directory) if directory else cache_dir()
    d.mkdir(parents=True, exist_ok=True)
    target = d / MEMBER
    if target.exists() and sha256_file(target) == SHA256:
        return target
    with urllib.request.urlopen(URL, timeout=120) as resp:      # noqa: S310  (fixed https URL, hash-checked below)
        blob = resp.read()
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        data = z.read(MEMBER)
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise RuntimeError("downloaded ResNet-18 weights do not match the pinned SHA-256; refusing to use them")
    tmp = target.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(target)
    return target
