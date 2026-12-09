"""OpenCV overlay rendering for the scanner window.

Pure functions: numpy images in, new numpy images out (inputs are never
modified). Text drawn with cv2.putText must be ASCII only, so every string
goes through :func:`to_ascii` before drawing.
"""

from __future__ import annotations

import unicodedata

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX

# BGR colours handy for status lines.
WHITE = (255, 255, 255)
GREEN = (80, 220, 80)
YELLOW = (0, 220, 255)
RED = (60, 60, 255)
GRAY = (180, 180, 180)
CYAN = (255, 220, 0)


def to_ascii(text: str) -> str:
    """Strip accents and replace any remaining non-ASCII char with '?'."""
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return text.encode("ascii", "replace").decode("ascii")


def _as_bgr(img: np.ndarray) -> np.ndarray:
    """Return a contiguous uint8 3-channel copy of ``img``."""
    img = np.asarray(img)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim == 3 and img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if img.ndim == 3 and img.shape[2] == 1:
        return cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2BGR)
    return np.ascontiguousarray(img).copy()


def _match_size(depth_m: np.ndarray, shape: tuple) -> np.ndarray:
    """Resize a depth map (nearest) to the given image shape if needed."""
    depth = np.asarray(depth_m, dtype=np.float32)
    h, w = shape[:2]
    if depth.shape[:2] != (h, w):
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)
    return depth


def depth_colormap(depth_m: np.ndarray, dmin: float, dmax: float) -> np.ndarray:
    """Colourise a metric depth map with TURBO (near = warm, far = cold).

    Invalid pixels (NaN, inf, <= 0) are black. Valid values outside
    [dmin, dmax] are clipped to the range ends.
    """
    depth = np.asarray(depth_m, dtype=np.float32)
    if depth.ndim != 2:
        depth = depth.reshape(depth.shape[0], depth.shape[1])
    valid = np.isfinite(depth) & (depth > 0)
    span = max(float(dmax) - float(dmin), 1e-6)
    norm = np.zeros(depth.shape, dtype=np.float32)
    np.subtract(depth, float(dmin), out=norm, where=valid)
    norm = np.clip(norm / span, 0.0, 1.0)
    gray = (255.0 * (1.0 - norm)).astype(np.uint8)  # near -> 255 -> red
    colored = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
    colored[~valid] = 0
    return colored


def overlay_range_mask(bgr: np.ndarray, depth_m: np.ndarray, dmin: float, dmax: float,
                       alpha: float = 0.35) -> np.ndarray:
    """Tint pixels whose depth is within [dmin, dmax] green; darken too-far ones.

    Pixels with invalid depth (0/NaN/inf) or closer than dmin are left
    untouched. Returns a new image.
    """
    out = _as_bgr(bgr)
    depth = _match_size(depth_m, out.shape)
    finite = np.isfinite(depth)
    valid = finite & (depth > 0)
    in_range = valid & (depth >= dmin) & (depth <= dmax)
    too_far = valid & (depth > dmax)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    if in_range.any():
        green = np.array([0, 255, 0], dtype=np.float32)
        px = out[in_range].astype(np.float32)
        out[in_range] = np.clip(px * (1.0 - alpha) + green * alpha, 0, 255).astype(np.uint8)
    if too_far.any():
        out[too_far] = (out[too_far].astype(np.float32) * (1.0 - alpha)).astype(np.uint8)
    return out


def _blend_rect(img: np.ndarray, x0: int, y0: int, x1: int, y1: int,
                color=(0, 0, 0), alpha: float = 0.55) -> None:
    """In-place semi-transparent filled rectangle, clipped to the image."""
    h, w = img.shape[:2]
    x0, x1 = max(0, int(x0)), min(w, int(x1))
    y0, y1 = max(0, int(y0)), min(h, int(y1))
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1].astype(np.float32)
    col = np.array(color, dtype=np.float32)
    img[y0:y1, x0:x1] = np.clip(roi * (1.0 - alpha) + col * alpha, 0, 255).astype(np.uint8)


def draw_status(bgr: np.ndarray, lines: list[tuple[str, tuple]], origin: tuple = (8, 8),
                scale: float = 0.5, thickness: int = 1, alpha: float = 0.55,
                padding: int = 6) -> np.ndarray:
    """Draw status lines on a semi-transparent panel in the top-left corner.

    ``lines`` is a list of ``(text, bgr_color)``; text is forced to ASCII.
    """
    out = _as_bgr(bgr)
    items = [(to_ascii(t), tuple(int(c) for c in (col if col is not None else WHITE)))
             for t, col in (lines or [])]
    if not items:
        return out
    sizes = [cv2.getTextSize(t, FONT, scale, thickness) for t, _ in items]
    line_h = max(s[0][1] + s[1] for s in sizes) + 4
    width = max(s[0][0] for s in sizes)
    x0, y0 = int(origin[0]), int(origin[1])
    _blend_rect(out, x0, y0, x0 + width + 2 * padding, y0 + line_h * len(items) + 2 * padding,
                alpha=alpha)
    base = max(s[1] for s in sizes)
    y = y0 + padding
    for text, col in items:
        y += line_h
        cv2.putText(out, text, (x0 + padding, y - base - 2), FONT, scale, col, thickness,
                    cv2.LINE_AA)
    return out


def draw_help(bgr: np.ndarray, keys: list[tuple[str, str]], scale: float = 0.45,
              thickness: int = 1, alpha: float = 0.6) -> np.ndarray:
    """Draw a key-help bar at the bottom: ``[KEY] action  [KEY] action ...``.

    Wraps onto several rows when it does not fit the image width.
    """
    out = _as_bgr(bgr)
    entries = [f"[{to_ascii(k)}] {to_ascii(a)}" for k, a in (keys or [])]
    if not entries:
        return out
    h, w = out.shape[:2]
    pad, gap = 6, 14
    rows: list[list[str]] = [[]]
    row_w = 0
    for e in entries:
        ew = cv2.getTextSize(e, FONT, scale, thickness)[0][0]
        needed = ew if not rows[-1] else row_w + gap + ew
        if rows[-1] and needed > w - 2 * pad:
            rows.append([e])
            row_w = ew
        else:
            rows[-1].append(e)
            row_w = needed
    (_, th), base = cv2.getTextSize("Ag", FONT, scale, thickness)
    line_h = th + base + 6
    bar_h = line_h * len(rows) + pad
    _blend_rect(out, 0, h - bar_h, w, h, alpha=alpha)
    y = h - bar_h + pad // 2
    for row in rows:
        y += line_h
        x = pad
        for e in row:
            cv2.putText(out, e, (x, y - base - 2), FONT, scale, WHITE, thickness, cv2.LINE_AA)
            x += cv2.getTextSize(e, FONT, scale, thickness)[0][0] + gap
    return out


def draw_banner(bgr: np.ndarray, text: str, color: tuple = RED, scale: float = 0.7,
                thickness: int = 2, alpha: float = 0.6) -> np.ndarray:
    """Centered warning banner (e.g. "Rastreamento perdido - volte devagar")."""
    out = _as_bgr(bgr)
    text = to_ascii(text)
    if not text:
        return out
    h, w = out.shape[:2]
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thickness)
    x = max(0, (w - tw) // 2)
    y = h // 2
    _blend_rect(out, x - 10, y - th - 10, x + tw + 10, y + base + 10, alpha=alpha)
    cv2.putText(out, text, (x, y), FONT, scale, tuple(int(c) for c in color), thickness, cv2.LINE_AA)
    return out


def compose(left_bgr: np.ndarray, right_bgr: np.ndarray | None) -> np.ndarray:
    """Place two images side by side; the right one is resized to the left's height."""
    left = _as_bgr(left_bgr)
    if right_bgr is None:
        return left
    right = _as_bgr(right_bgr)
    h = left.shape[0]
    if right.shape[0] != h:
        new_w = max(1, int(round(right.shape[1] * h / max(1, right.shape[0]))))
        right = cv2.resize(right, (new_w, h), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(np.hstack([left, right]))


__all__ = [
    "to_ascii", "depth_colormap", "overlay_range_mask", "draw_status", "draw_help",
    "draw_banner", "compose", "WHITE", "GREEN", "YELLOW", "RED", "GRAY", "CYAN",
]
