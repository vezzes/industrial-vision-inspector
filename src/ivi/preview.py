"""See what the segmentation finds before training on a line: outlines, areas and numbers to set the area limits."""

from __future__ import annotations

import cv2
import numpy as np

from .segment import SegmentConfig, detect_items

_COLOURS = ((0, 200, 0), (0, 160, 255), (255, 120, 0), (200, 0, 200), (0, 220, 220))


def preview_segmentation(frames: list[np.ndarray], seg: SegmentConfig, columns: int = 2, max_width: int = 480
                         ) -> tuple[np.ndarray, dict]:
    """Returns (montage of the frames with each found product outlined and its area written next to it, statistics)."""
    if not frames:
        raise ValueError("no frames to preview")
    tiles, areas, border_touching, counts = [], [], 0, []
    for img in frames:
        dets, labels = detect_items(img, seg)
        vis = img.copy()
        for k, d in enumerate(dets):
            mask = (labels == d.label).astype(np.uint8)
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            col = _COLOURS[k % len(_COLOURS)]
            cv2.drawContours(vis, cnts, -1, col, 2)
            cv2.putText(vis, f"{d.area}", (int(d.cx) - 16, int(d.cy) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
            if d.touches_border:
                border_touching += 1
            else:
                areas.append(d.area)
        counts.append(len(dets))
        cv2.putText(vis, f"{len(dets)} found ({seg.method})", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        if vis.shape[1] > max_width:
            f = max_width / vis.shape[1]
            vis = cv2.resize(vis, (max_width, max(1, round(vis.shape[0] * f))), interpolation=cv2.INTER_AREA)
        tiles.append(vis)
    h = max(t.shape[0] for t in tiles)
    w = max(t.shape[1] for t in tiles)
    rows = []
    for i in range(0, len(tiles), columns):
        row = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, w - t.shape[1], cv2.BORDER_CONSTANT, value=(30, 30, 30))
               for t in tiles[i:i + columns]]
        row += [np.full((h, w, 3), 30, np.uint8)] * (columns - len(row))
        rows.append(np.hstack(row))
    stats: dict = {"frames": len(frames), "products_per_frame_mean": float(np.mean(counts)),
                   "frames_with_no_product": int(sum(c == 0 for c in counts)),
                   "touching_the_frame_edge": border_touching}
    if areas:
        a = np.asarray(areas)
        stats["area_px"] = {"min": int(a.min()), "p05": float(np.percentile(a, 5)), "median": float(np.median(a)),
                            "p95": float(np.percentile(a, 95)), "max": int(a.max())}
        stats["starting_values"] = {"min_area": int(0.5 * np.median(a)), "max_area": int(1.6 * np.percentile(a, 95))}
    else:
        stats["hint"] = "nothing found: change segment.method or the threshold, or check the frame orientation"
    return np.vstack(rows), stats
