"""One persistent mesh per semantic track. Use measured image motion to time vertical turns."""

from pose import *
import hashlib


def yaw_curve(st, rect, valid, flow, meta):
    width = median_filter(rect[:, 2], 7)
    shift = flow[:, 0] - np.diff(rect[:, 0], prepend=rect[0, 0])
    shift[~valid] = 0
    omega = -2 * shift / np.maximum(width, 0.68 * np.percentile(width, 80))
    omega = np.clip(omega, -0.13, 0.13)
    angle = np.cumsum(smooth(omega, 2))
    drift = abs(angle[-1] - angle[0])
    confidence = drift / max(0.01, np.abs(np.diff(angle)).sum())
    if valid.mean() < 0.80 or confidence < 0.44 or drift < 0.50:
        return None
    if not meta.get("spin") and drift < 0.90:
        return None
    angle = smooth(angle, 2)
    # Orthographic point tracks underestimate turns at silhouette boundaries.
    # Constrain to a half-turn only when side/back evidence spans the entire range.
    span = drift * 1.78
    if np.min(width) < 0.72 * np.max(width) and drift > 1.15 and span < 3.8:
        span = np.pi
    return (angle - angle[0]) * (span / drift)
