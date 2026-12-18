"""Object-level motion tracking, N-frame trajectory compositing and cut continuity (v0.3.0).

Three building blocks on top of the classic 3-frame ghost compositor:

1. `track_objects(frames)`:
   Finds *which thing moves where*. For every step (frame i -> i+1) the changed pixels are
   grouped into regions; the centroid of a region's change sits halfway between the object's
   two positions, so the centroids of successive steps trace the object's path. No background
   model is needed, which keeps it correct when an object slows down, stops or starts from
   rest. Whole-frame camera pans are estimated by phase correlation and removed first, so a
   track is expressed relative to the scene, not relative to the screen edge.

2. `compose_trajectory(frames)`:
   One image for 3..8 frames. Newest frame stays 100% solid; earlier positions of each
   tracked object are painted as fading ghosts (never on top of the current subject),
   with a numbered polyline + arrow so reading order is unambiguous.

3. `compare_cut(before, after)`:
   Side-by-side "A | B" image for the frames right before and right after a cut plus a
   numeric verdict on whether motion direction and speed carry across the cut.

Needs at least 3 frames to tell direction: with only 2 frames "object left here" and
"object arrived here" are mathematically indistinguishable, so no track is reported.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .core import (
    PAN_RESIDUAL_HINT,
    STEADY_CAMERA_HINT,
    WIDE_CHANGE_HINT,
    WIDE_CHANGE_SPREAD,
    GhostConfig,
    _change_spread,
    _prepare_frame,
    compose_ghost_result,
)
from .flow import FlowObject, camera_steady, follow_patches

TRAJECTORY_PROMPT_ZH = (
    "你看到的图片是「Ghost Vision 轨迹图」，把一小段连续画面压进了一张图：\n"
    "- 清晰实色的是「最新一帧」，也就是现在；\n"
    "- 运动物体在更早时刻的位置以半透明残影画出，越淡越早；\n"
    "- 带编号的圆点连成折线表示该物体的运动路径：数字 1 最早，数字越大越新，箭头指向物体现在的位置；\n"
    "- 圆点间距大表示这一步动得快，间距小表示慢，间距突然变化表示加减速或卡顿；\n"
    "- 如果图片是左上角带数字的多宫格，则每格是一帧完整画面，没有残影：数字 1 最早，数字越大越新，先左后右、先上后下，"
    "请逐格对比景物的大小和位置变化（景物整体变大 = 镜头推近，整体变小 = 镜头拉远）；\n"
    "- 如果图片左右并排标着 A 和 B，则 A 是切镜前最后一小段，B 是切镜后第一小段，请比较两侧的运动方向与速度是否衔接；\n"
    "- 如附带 motion_hint / tracks 字段，其中的方向与位移是数学计算结果，请结合判断，不要把残影当成多个独立物体。"
)

TRAJECTORY_PROMPT_EN = (
    "This image is a Ghost Vision trajectory frame that packs a short burst of video into one picture:\n"
    "- The sharp, solid content is the newest frame (now);\n"
    "- Earlier positions of each moving object are drawn as translucent ghosts, fainter = older;\n"
    "- Numbered dots joined by a polyline show the object's path: 1 is the oldest, larger numbers are newer, "
    "and the arrowhead points at where the object is now;\n"
    "- Wide dot spacing means fast, tight spacing means slow, a sudden change means acceleration or a hitch;\n"
    "- If the picture is a grid of tiles numbered in the top-left corner, every tile is one complete frame without "
    "ghosts: 1 is the oldest, larger numbers are newer, read left to right then top to bottom, and compare the size "
    "and position of the scenery across tiles (everything growing = push-in, everything shrinking = pull-out);\n"
    "- If the picture is a side-by-side pair labelled A and B, A is the last moment before a cut and B the first "
    "moment after it: compare whether direction and speed carry across;\n"
    "- Any `motion_hint` / `tracks` fields are computed numerically: use them, and never read ghosts as separate objects."
)

_TRACK_COLORS = [(255, 255, 255), (255, 214, 10), (64, 224, 255), (255, 130, 240)]
_DIR_LABELS = ["向右", "向右上", "向上", "向左上", "向左", "向左下", "向下", "向右下"]


@dataclass
class TrackConfig:
    """Tuning knobs for object-level tracking."""

    # Frames are analysed at this width (keeps tracking at a few milliseconds).
    analysis_width: int = 320
    # Mean abs RGB difference between consecutive frames that counts as a change.
    fg_threshold: float = 0.08
    # Smallest change blob (analysis pixels) that counts in one step.
    min_area_px: int = 5
    # Net displacement (percent of frame width) below which a region is "changing in place".
    min_displacement_pct: float = 2.0
    # Mean changed area per step (percent of the frame) a track needs to be reported. Real
    # footage is full of tiny coherent flickers (grass, hair, tentacles); measured on sample
    # clips they stay below ~0.07%, so smaller movers get a ghost but no direction claim.
    min_object_area_pct: float = 0.10
    # Blobs of one fast mover are linked when closer than this (percent of frame width).
    link_distance_pct: float = 20.0
    # Appearance check: error after moving the old content along must drop below this share
    # of the error without moving it, otherwise the "track" is flicker and is discarded.
    verify_ratio: float = 0.45
    # Net displacement / path length: 1.0 is a straight line, noise wanders near 0.
    min_straightness: float = 0.7
    # Largest allowed ratio between a track's biggest and smallest per-step change area.
    max_area_ratio: float = 8.0
    # Follow the pixels themselves where change centroids give no clear path: drawn animation
    # with held poses, spinning or deforming objects, bounces, starts from rest.
    appearance_fallback: bool = True
    # Estimate and remove whole-frame camera translation before tracking.
    compensate_camera: bool = True
    # Camera compensation is only considered when at least this share of pixels changed.
    camera_change_ratio: float = 0.30
    # Give up on local tracking when more than this share of the frame changed.
    max_fg_ratio: float = 0.40
    # Report at most this many objects, largest motion first.
    max_objects: int = 4


@dataclass
class ObjectTrack:
    """One moving object followed across the burst (coordinates in percent of the frame)."""

    id: int
    frames: list[int]
    points_pct: list[tuple[float, float]]
    area_pct: float
    # Net displacement: dx in percent of frame width, dy in percent of frame height.
    dx_pct: float
    dy_pct: float
    # Straight-line distance and travelled path length, both in percent of frame WIDTH.
    distance_pct: float
    path_pct: float
    direction: str
    position: str
    speed_trend: str
    notes: list[str] = field(default_factory=list)
    # False when the object stopped before the newest frame.
    moving_at_end: bool = True
    # "change": path from change centroids; "appearance": path from following the pixels.
    method: str = "change"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "direction": self.direction,
            "position": self.position,
            "dx_pct": round(self.dx_pct, 1),
            "dy_pct": round(self.dy_pct, 1),
            "distance_pct": round(self.distance_pct, 1),
            "path_pct": round(self.path_pct, 1),
            "area_pct": round(self.area_pct, 2),
            "speed_trend": self.speed_trend,
            "notes": self.notes,
            "moving_at_end": self.moving_at_end,
            "method": self.method,
            "frames": [f + 1 for f in self.frames],
            "points_pct": [[round(x, 1), round(y, 1)] for x, y in self.points_pct],
        }


@dataclass
class MotionTracking:
    """Result of `track_objects`."""

    frame_count: int
    tracks: list[ObjectTrack] = field(default_factory=list)
    # Whole-frame content shift oldest -> newest, or None when the camera is steady.
    camera: dict | None = None
    in_place_regions: int = 0
    # Share of the frame that changed at some point in the burst (after camera compensation).
    change_ratio: float = 0.0
    skipped_reason: str = ""
    hint: str = ""
    # Internals used by the compositor (analysis resolution): per older frame, where to paint
    # its ghost; and where the tracked subjects are right now (never painted over).
    _ghost: np.ndarray | None = field(default=None, repr=False)
    _current: np.ndarray | None = field(default=None, repr=False)
    _shifts: list[tuple[int, int]] = field(default_factory=list, repr=False)
    _size: tuple[int, int] = field(default=(0, 0), repr=False)

    def explained_mask(self) -> np.ndarray | None:
        """72x128 mask of the pixels whose change belongs to a tracked object, None without tracks.

        Following pixels also works on scenery that a zoom carries along, so appearance tracks
        never explain a change away.
        """
        if not self.tracks or self._ghost is None or self._current is None:
            return None
        if any(t.method == "appearance" for t in self.tracks):
            return None
        mask = _dilate(self._ghost.any(axis=0) | self._current)
        return _upsample_mask(mask, (128, 72)) > 0.0

    def to_dict(self) -> dict:
        return {
            "frame_count": self.frame_count,
            "tracks": [t.to_dict() for t in self.tracks],
            "camera": self.camera,
            "in_place_regions": self.in_place_regions,
            "change_ratio": round(self.change_ratio, 3),
            "skipped_reason": self.skipped_reason,
            "hint": self.hint,
        }


@dataclass
class TrajectoryResult:
    """Composed trajectory image plus tracking metadata."""

    image: Image.Image
    mode_used: str
    tracking: MotionTracking

    @property
    def hint(self) -> str:
        return self.tracking.hint

    def to_dict(self) -> dict:
        data = self.tracking.to_dict()
        data["mode_used"] = self.mode_used
        return data


@dataclass
class CutContinuityResult:
    """Side-by-side A|B image and continuity verdict for one cut."""

    image: Image.Image
    verdict: str
    hint: str
    before: TrajectoryResult
    after: TrajectoryResult
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "hint": self.hint,
            "details": self.details,
            "before": self.before.to_dict(),
            "after": self.after.to_dict(),
        }


# --------------------------------------------------------------------------- helpers


def _shift_candidates(prev_gray: np.ndarray, curr_gray: np.ndarray, top_k: int = 4) -> list[tuple[int, int]]:
    """Strongest whole-frame (dx, dy) content shifts from prev -> curr via phase correlation.

    Positive dx: content moved right. Positive dy: content moved down. Several peaks are
    returned because a large high-contrast moving object can out-vote the background; the
    caller picks the candidate that actually aligns most of the frame.
    """
    h, w = prev_gray.shape
    window = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    a = (prev_gray - float(prev_gray.mean())) * window
    b = (curr_gray - float(curr_gray.mean())) * window
    cross = np.fft.rfft2(b) * np.conj(np.fft.rfft2(a))
    corr = np.fft.irfft2(cross / (np.abs(cross) + 1e-6), s=(h, w))
    out: list[tuple[int, int]] = []
    for _ in range(top_k):
        py, px = divmod(int(np.argmax(corr)), w)
        out.append((int(px - w if px > w // 2 else px), int(py - h if py > h // 2 else py)))
        # Suppress this peak (with wrap-around) before looking for the next one.
        corr[np.ix_(np.arange(py - 2, py + 3) % h, np.arange(px - 2, px + 3) % w)] = -np.inf
    return out


def _shift_content(arr: np.ndarray, dx: int, dy: int, fill: float) -> np.ndarray:
    """Move array content by (dx, dy) pixels, filling uncovered area with `fill`."""
    if dx == 0 and dy == 0:
        return arr
    out = np.full_like(arr, fill)
    h, w = arr.shape[:2]
    if abs(dx) >= w or abs(dy) >= h:
        return out
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    out[yd, xd] = arr[ys, xs]
    return out


def _neighbourhood(mask: np.ndarray, reducer) -> np.ndarray:
    """3x3 dilation (reducer=np.maximum) or erosion (reducer=np.minimum) of a bool mask."""
    pad_value = reducer is np.minimum
    p = np.pad(mask, 1, constant_values=pad_value)
    h, w = mask.shape
    out = p[1 : h + 1, 1 : w + 1]
    for oy in (0, 1, 2):
        for ox in (0, 1, 2):
            if oy == 1 and ox == 1:
                continue
            out = reducer(out, p[oy : oy + h, ox : ox + w])
    return out


def _dilate(mask: np.ndarray) -> np.ndarray:
    return _neighbourhood(mask, np.maximum)


def _label_regions(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """8-connected component labelling without SciPy (mask is small: analysis resolution)."""
    h, w = mask.shape
    grid = mask.tolist()
    labels = [[0] * w for _ in range(h)]
    count = 0
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if labels[y0][x0]:
            continue
        count += 1
        labels[y0][x0] = count
        stack = [(y0, x0)]
        while stack:
            y, x = stack.pop()
            for ny in (y - 1, y, y + 1):
                if ny < 0 or ny >= h:
                    continue
                row, lab_row = grid[ny], labels[ny]
                for nx in (x - 1, x, x + 1):
                    if 0 <= nx < w and row[nx] and not lab_row[nx]:
                        lab_row[nx] = count
                        stack.append((ny, nx))
    return np.asarray(labels, dtype=np.int32), count


def _direction_label(dx_px: float, dy_px: float) -> str:
    angle = math.degrees(math.atan2(-dy_px, dx_px)) % 360.0
    return _DIR_LABELS[int(((angle + 22.5) % 360.0) // 45.0)]


def _position_label(x_pct: float, y_pct: float) -> str:
    col = "左" if x_pct < 33.3 else ("右" if x_pct > 66.7 else "")
    row = "上" if y_pct < 33.3 else ("下" if y_pct > 66.7 else "")
    if col and row:
        return f"{col}{row}"
    if col:
        return f"{col}侧"
    if row:
        return f"{row}方"
    return "中央"


def _speed_profile(steps: list[int], mids: list[tuple[float, float]], width: int) -> tuple[str, list[str]]:
    """Speed trend and hitch notes from per-step change centroids (analysis pixels).

    The gap between two neighbouring midpoints is the object's speed averaged over two steps.
    A step in which nothing changed at all is a frame where the object did not move.
    """
    notes: list[str] = []
    for a, b in zip(steps, steps[1:]):
        if b - a == 2:
            notes.append(f"第{a + 2}→{a + 3}帧几乎没动（疑似卡顿）")
    gaps = [
        math.hypot(mids[k][0] - mids[k - 1][0], mids[k][1] - mids[k - 1][1]) / (steps[k] - steps[k - 1])
        for k in range(1, len(mids))
    ]
    if len(gaps) < 2:
        return "", notes
    half = len(gaps) // 2
    early, late = float(np.mean(gaps[:half])), float(np.mean(gaps[-half:]))
    if late > early * 1.45:
        trend = "加速"
    elif late < early * 0.69:
        trend = "减速"
    else:
        trend = "匀速"
    median_gap = float(np.median(gaps))
    worst = int(np.argmax(gaps))
    if len(gaps) >= 3 and median_gap >= 0.012 * width and gaps[worst] > median_gap * 2.2:
        notes.append(f"第{steps[worst] + 1}→{steps[worst + 1] + 2}帧之间位移突增（疑似跳变/掉帧）")
    return trend, notes


def _analysis_stack(frames: Sequence[Image.Image], width: int) -> np.ndarray:
    w0, h0 = frames[-1].size
    w = min(width, w0)
    h = max(8, int(round(h0 * (w / float(w0)))))
    return np.stack(
        [np.asarray(f.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32) for f in frames]
    )


def _alignment_error(frame_gray: np.ndarray, ref_gray: np.ndarray, dx: int, dy: int) -> float:
    """Median abs error after moving `frame_gray` content by (dx, dy); robust to a moving subject."""
    shifted = _shift_content(frame_gray, dx, dy, np.nan)
    valid = ~np.isnan(shifted)
    if valid.mean() < 0.2:
        return float("inf")
    return float(np.median(np.abs(shifted[valid] - ref_gray[valid]))) / 255.0


def _changed_fraction(frame_gray: np.ndarray, ref_gray: np.ndarray, dx: int, dy: int, threshold: float) -> float:
    """Share of pixels still different after moving `frame_gray` content by (dx, dy)."""
    shifted = _shift_content(frame_gray, dx, dy, np.nan)
    valid = ~np.isnan(shifted)
    if valid.mean() < 0.2:
        return float("inf")
    return float(np.mean(np.abs(shifted[valid] - ref_gray[valid]) / 255.0 > threshold))


def _is_widespread(mask: np.ndarray) -> bool:
    """True when the changed pixels are scattered across the frame rather than one compact blob."""
    ys, xs = np.nonzero(mask)
    if xs.size < 12:
        return False
    h, w = mask.shape
    span_x = float(np.percentile(xs, 95) - np.percentile(xs, 5)) / w
    span_y = float(np.percentile(ys, 95) - np.percentile(ys, 5)) / h
    return span_x * span_y >= _SPARSE_PAN_MIN_SPREAD


# A pan across a scene with large flat areas (sky, walls) changes only a small share of the
# pixels, so the "most of the frame changed" test never fires and every edge would be tracked
# as its own object. Such a pan is accepted when the change is scattered over the frame and
# one whole-frame shift removes most of it. A single object on a flat background stays an
# object: its change is compact.
_SPARSE_PAN_MIN_CHANGE = 0.01
_SPARSE_PAN_MIN_SPREAD = 0.15
_SPARSE_PAN_MAX_RESIDUAL = 0.45


def _estimate_camera(stack: np.ndarray, cfg: TrackConfig) -> tuple[list[tuple[int, int]], bool]:
    """Content shift needed to align every frame with the newest one.

    Each frame is matched against the newest frame directly (seeded by the frame-to-frame
    estimate), so rounding errors do not pile up across a long burst.
    """
    n, h, w = stack.shape[:3]
    gray = stack @ np.asarray([0.299, 0.587, 0.114], dtype=np.float32)
    ref = gray[n - 1]
    shifts: list[tuple[int, int]] = [(0, 0)] * n
    moved = False
    for i in range(n - 2, -1, -1):
        prev_x, prev_y = shifts[i + 1]
        pair_mask = np.abs(gray[i] - gray[i + 1]) / 255.0 > cfg.fg_threshold
        changed = float(np.mean(pair_mask))
        best = (prev_x, prev_y)
        dense = changed >= cfg.camera_change_ratio
        sparse = not dense and changed >= _SPARSE_PAN_MIN_CHANGE and _is_widespread(pair_mask)
        if dense or sparse:
            candidates = {(prev_x + dx, prev_y + dy) for dx, dy in _shift_candidates(gray[i], gray[i + 1])}
            if i + 1 != n - 1:
                candidates.update(_shift_candidates(gray[i], ref))

            def score(dx: int, dy: int) -> float:
                if dense:
                    return _alignment_error(gray[i], ref, dx, dy)
                return _changed_fraction(gray[i], ref, dx, dy, cfg.fg_threshold)

            # A camera step must beat "no further motion" by a clear margin to be accepted.
            best_err = score(prev_x, prev_y) * (0.6 if dense else _SPARSE_PAN_MAX_RESIDUAL)
            for cx, cy in candidates:
                if abs(cx) > 0.45 * w or abs(cy) > 0.45 * h:
                    continue
                for ox in (-1, 0, 1):
                    for oy in (-1, 0, 1):
                        if (cx + ox, cy + oy) == (prev_x, prev_y):
                            continue
                        err = score(cx + ox, cy + oy)
                        if err < best_err:
                            best_err, best = err, (cx + ox, cy + oy)
        if best != (prev_x, prev_y):
            moved = True
        shifts[i] = best
    return shifts, moved


def _camera_summary(shift: tuple[int, int], size: tuple[int, int]) -> dict | None:
    w, h = size
    dx_pct = shift[0] / float(w) * 100.0
    dy_pct = shift[1] / float(h) * 100.0
    if abs(dx_pct) < 0.8 and abs(dy_pct) < 0.8:
        return None
    bits: list[str] = []
    cam: list[str] = []
    if dx_pct <= -0.8:
        bits.append("向左")
        cam.append("视角右转")
    elif dx_pct >= 0.8:
        bits.append("向右")
        cam.append("视角左转")
    if dy_pct <= -0.8:
        bits.append("向上")
        cam.append("视角下压")
    elif dy_pct >= 0.8:
        bits.append("向下")
        cam.append("视角上抬")
    return {
        "dx_pct": round(dx_pct, 1),
        "dy_pct": round(dy_pct, 1),
        "hint": f"画面整体{''.join(bits)}平移（疑似{'/'.join(cam)}）",
    }


# --------------------------------------------------------------------------- tracking


def _pair_change(a: np.ndarray, b: np.ndarray, tolerant: bool) -> np.ndarray:
    """Mean abs RGB difference in [0, 1] between two aligned frames (NaN = outside the frame).

    With `tolerant`, each pixel of `a` is compared with the best match in a 1-pixel
    neighbourhood of `b`: camera alignment is only pixel-accurate, and this removes the
    thin edge residue it leaves while real objects still stand out.
    """
    if not tolerant:
        return np.abs(a - b).mean(axis=2) / 255.0
    best = np.full(a.shape[:2], np.inf, dtype=np.float32)
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            d = np.abs(a - _shift_content(b, ox, oy, np.nan)).mean(axis=2) / 255.0
            best = np.fmin(best, d)
    return np.nan_to_num(best, nan=0.0, posinf=0.0)


def _reconstruct_centres(steps: list[int], mids: list[tuple[float, float]]) -> dict[int, tuple[float, float]]:
    """Object centre per frame from change-region centroids.

    The centroid of everything that changed between frame i and i+1 sits halfway between
    the object's two positions, whichever of them is "object" and which is "background".
    Averaging neighbouring midpoints therefore recovers the centre at the frame in between.
    """
    centres: dict[int, tuple[float, float]] = {}
    run_start = 0
    for k in range(1, len(steps) + 1):
        if k < len(steps) and steps[k] == steps[k - 1] + 1:
            continue
        run_steps, run_mids = steps[run_start:k], mids[run_start:k]
        if len(run_steps) == 1:
            # A lone step: only its midpoint is known.
            centres.setdefault(run_steps[0], run_mids[0])
            centres[run_steps[0] + 1] = run_mids[0]
        else:
            for j in range(1, len(run_steps)):
                centres[run_steps[j]] = (
                    (run_mids[j - 1][0] + run_mids[j][0]) / 2.0,
                    (run_mids[j - 1][1] + run_mids[j][1]) / 2.0,
                )
            first, last = run_steps[0], run_steps[-1]
            nxt, prv = centres[first + 1], centres[last]
            centres[first] = (2 * run_mids[0][0] - nxt[0], 2 * run_mids[0][1] - nxt[1])
            centres[last + 1] = (2 * run_mids[-1][0] - prv[0], 2 * run_mids[-1][1] - prv[1])
        run_start = k
    return centres


def _split_by_motion(
    old: np.ndarray,
    newest: np.ndarray,
    c_old: tuple[float, float],
    c_new: tuple[float, float],
    region_mask: np.ndarray,
    threshold: float,
    tolerant: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split "old frame differs from newest" into (behind, ahead, diff) relative to the motion.

    The half lying behind the motion is where the object was, the half ahead is where it is
    now. This holds whichever of the two states is the background.
    """
    h, w = region_mask.shape
    yy, xx = np.mgrid[0:h, 0:w]
    diff = _pair_change(old, newest, tolerant)
    differs = (diff > threshold) & region_mask
    vx, vy = c_new[0] - c_old[0], c_new[1] - c_old[1]
    ahead = (xx - (c_old[0] + c_new[0]) / 2.0) * vx + (yy - (c_old[1] + c_new[1]) / 2.0) * vy > 0
    return differs & ~ahead, differs & ahead, diff


def _verify_motion(
    old: np.ndarray,
    newest: np.ndarray,
    c_old: tuple[float, float],
    c_new: tuple[float, float],
    region_mask: np.ndarray,
    cfg: TrackConfig,
    tolerant: bool,
) -> bool:
    """Appearance check: does the old frame's content, moved by the claimed displacement,
    actually reproduce what the newest frame shows at the object's current position?

    A real mover carries its pixels along, so the motion-compensated error collapses.
    Flicker, shimmer and compression noise change in place: moving them explains nothing.
    """
    _, now_mask, _ = _split_by_motion(old, newest, c_old, c_new, region_mask, cfg.fg_threshold, tolerant)
    ys, xs = np.nonzero(now_mask)
    if len(ys) < cfg.min_area_px:
        return False
    h, w = now_mask.shape
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    box_mask = now_mask[y0:y1, x0:x1]
    target = newest[y0:y1, x0:x1]
    # Same plain measure for both errors (the tolerant diff is only used to find the mask).
    in_place_err = np.abs(old[y0:y1, x0:x1] - target).mean(axis=2)[box_mask] / 255.0
    in_place_err = in_place_err[~np.isnan(in_place_err)]
    if not len(in_place_err):
        return False
    static_err = float(in_place_err.mean())
    base_dx, base_dy = int(round(c_new[0] - c_old[0])), int(round(c_new[1] - c_old[1]))
    best = float("inf")
    for oy in (-2, -1, 0, 1, 2):
        for ox in (-2, -1, 0, 1, 2):
            sx0, sy0 = x0 - (base_dx + ox), y0 - (base_dy + oy)
            if sx0 < 0 or sy0 < 0 or sx0 + (x1 - x0) > w or sy0 + (y1 - y0) > h:
                continue
            source = old[sy0 : sy0 + (y1 - y0), sx0 : sx0 + (x1 - x0)]
            err = np.abs(source - target).mean(axis=2)[box_mask] / 255.0
            err = err[~np.isnan(err)]
            if len(err) >= 0.5 * len(ys):
                best = min(best, float(err.mean()))
    return best <= cfg.verify_ratio * static_err


def _track_from_flow(obj: FlowObject, w: int, h: int, last_step: int) -> ObjectTrack:
    """Describe an appearance-tracked object the same way as a change-centroid track."""
    pts, frames = obj.points, obj.frames
    dx, dy = pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]
    net = math.hypot(dx, dy)
    hops = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:])]
    begin, end = obj.moving_steps[0], obj.moving_steps[-1]
    notes: list[str] = []
    # Where is the path farthest from the straight line between its ends?
    off = [abs((p[0] - pts[0][0]) * dy - (p[1] - pts[0][1]) * dx) / net for p in pts]
    along = [((p[0] - pts[0][0]) * dx + (p[1] - pts[0][1]) * dy) / net for p in pts]
    bend = [max(o, -a, a - net) for o, a in zip(off, along)]
    k = int(np.argmax(bend))
    if 0 < k < len(pts) - 1 and bend[k] >= max(0.01 * w, 0.2 * net):
        first = _direction_label(pts[k][0] - pts[0][0], pts[k][1] - pts[0][1])
        second = _direction_label(pts[-1][0] - pts[k][0], pts[-1][1] - pts[k][1])
        if first != second:
            notes.append(f"途中转向（先{first}、后{second}）")
    held = [s for s in range(begin + 1, end) if s not in obj.moving_steps]
    if held:
        notes.append(f"移动途中有 {len(held)} 步停格（手绘动画常见的重复帧，或卡顿）")
    if frames[0] > 0:
        notes.append(f"只从第 {frames[0] + 1} 帧起追踪到，之前的位移未计入")
    if begin > 0 and frames[0] == 0:
        notes.append(f"前 {begin + 1} 帧静止，之后才起步")
    if end != last_step:
        notes.append(f"第 {end + 2} 帧之后停住")
    span = hops[begin - frames[0] : end - frames[0] + 1]
    trend = ""
    if len(span) >= 3 and not held:
        half = len(span) // 2
        early, late = float(np.mean(span[:half])), float(np.mean(span[-half:]))
        trend = "加速" if late > early * 1.45 else ("减速" if late < early * 0.69 else "匀速")
    return ObjectTrack(
        id=0,
        frames=list(frames),
        points_pct=[(x / w * 100.0, y / h * 100.0) for x, y in pts],
        area_pct=float(obj.mask.mean()) * 100.0,
        dx_pct=dx / w * 100.0,
        dy_pct=dy / h * 100.0,
        distance_pct=net / w * 100.0,
        path_pct=max(sum(hops), net) / w * 100.0,
        direction=_direction_label(dx, dy),
        position=_position_label(pts[-1][0] / w * 100.0, pts[-1][1] / h * 100.0),
        speed_trend=trend,
        notes=notes,
        moving_at_end=end == last_step,
        method="appearance",
    )


def track_objects(
    frames_chronological: Sequence[Image.Image],
    config: TrackConfig | None = None,
) -> MotionTracking:
    """Track moving objects across 3+ same-sized frames ordered oldest -> newest."""
    cfg = config or TrackConfig()
    frames = list(frames_chronological)
    n = len(frames)
    result = MotionTracking(frame_count=n)
    if n < 3:
        result.skipped_reason = "少于 3 帧，无法区分物体的来向与去向"
        result.hint = result.skipped_reason
        return result

    stack = _analysis_stack(frames, cfg.analysis_width)
    h, w = stack.shape[1:3]
    result._size = (w, h)

    shifts: list[tuple[int, int]] = [(0, 0)] * n
    camera_moved = False
    if cfg.compensate_camera:
        shifts, camera_moved = _estimate_camera(stack, cfg)
    result._shifts = shifts
    if camera_moved:
        aligned = np.stack(
            [_shift_content(stack[i], shifts[i][0], shifts[i][1], np.nan) for i in range(n)]
        )
        result.camera = _camera_summary(shifts[0], (w, h))
    else:
        aligned = stack

    # One change map per step (frame i -> i+1). No background model is involved, so an object
    # that slows down, stops or starts from rest cannot corrupt the estimate.
    change = np.stack(
        [_pair_change(aligned[i], aligned[i + 1], camera_moved) > cfg.fg_threshold for i in range(n - 1)]
    )
    result._ghost = np.zeros((n - 1, h, w), dtype=bool)
    result._current = np.zeros((h, w), dtype=bool)

    result.change_ratio = float(change.any(axis=0).mean())
    if result.change_ratio > cfg.max_fg_ratio:
        result.skipped_reason = "画面大面积变化，未做物体级追踪"
        result.hint = describe_tracking(result)
        return result

    labels, count = _label_regions(_dilate(change.any(axis=0)))
    steps_n = n - 1
    area = np.zeros((steps_n, count + 1), dtype=np.float64)
    sum_x = np.zeros_like(area)
    sum_y = np.zeros_like(area)
    for i in range(steps_n):
        ys, xs = np.nonzero(change[i])
        if len(ys):
            lab = labels[ys, xs]
            area[i] = np.bincount(lab, minlength=count + 1)
            sum_x[i] = np.bincount(lab, weights=xs, minlength=count + 1)
            sum_y[i] = np.bincount(lab, weights=ys, minlength=count + 1)
    present = area >= cfg.min_area_px

    # A fast object leaves one separate blob per position; each blob shows up in at most two
    # steps (arriving, then leaving). Blobs that change in the same step, are of similar size
    # and lie close together are the "from" and "to" of one mover: join them.
    parent = list(range(count + 1))

    def find(r: int) -> int:
        while parent[r] != r:
            parent[r] = parent[parent[r]]
            r = parent[r]
        return r

    position_blob = present.sum(axis=0) <= 2
    gate = cfg.link_distance_pct / 100.0 * w
    for i in range(steps_n):
        cand = [r for r in range(1, count + 1) if present[i, r]]
        pairs: list[tuple[float, int, int]] = []
        for ai, ra in enumerate(cand):
            for rb in cand[ai + 1 :]:
                # At least one side must be a lone position blob; two regions that each
                # already carry their own motion are two different objects.
                if not (position_blob[ra] or position_blob[rb]):
                    continue
                if not 0.35 <= area[i, ra] / area[i, rb] <= 2.9:
                    continue
                dist = math.hypot(
                    sum_x[i, ra] / area[i, ra] - sum_x[i, rb] / area[i, rb],
                    sum_y[i, ra] / area[i, ra] - sum_y[i, rb] / area[i, rb],
                )
                if dist <= gate:
                    pairs.append((dist, ra, rb))
        used: set[int] = set()
        for _, ra, rb in sorted(pairs):
            if ra in used or rb in used:
                continue
            used.update((ra, rb))
            parent[find(ra)] = find(rb)

    groups: dict[int, list[int]] = {}
    for r in range(1, count + 1):
        groups.setdefault(find(r), []).append(r)

    # Precision over recall: a hint reaches the VLM as "computed fact", so it must not be noise.
    # Flicker, foliage shimmer and compression artefacts also produce change blobs, but they do
    # not advance in a straight line step after step, so only coherent tracks are kept.
    min_disp = cfg.min_displacement_pct / 100.0 * w
    need_steps = 2 if steps_n <= 3 else 3
    accepted: list[tuple[float, ObjectTrack, list[int], dict[int, tuple[float, float]]]] = []
    in_place = 0
    for regions in groups.values():
        g_area = area[:, regions].sum(axis=1)
        steps = [i for i in range(steps_n) if g_area[i] >= cfg.min_area_px]
        if not steps:
            continue
        mids = [
            (sum_x[i, regions].sum() / g_area[i], sum_y[i, regions].sum() / g_area[i]) for i in steps
        ]
        net_x, net_y = mids[-1][0] - mids[0][0], mids[-1][1] - mids[0][1]
        net = math.hypot(net_x, net_y)
        path = sum(math.hypot(mids[k][0] - mids[k - 1][0], mids[k][1] - mids[k - 1][1]) for k in range(1, len(mids)))
        forward = all(
            (mids[k][0] - mids[k - 1][0]) * net_x + (mids[k][1] - mids[k - 1][1]) * net_y > 0
            for k in range(1, len(mids))
        )
        step_areas = [float(g_area[i]) for i in steps]
        coherent = (
            len(steps) >= need_steps
            and max(b - a for a, b in zip(steps, steps[1:])) <= 2
            and net >= min_disp
            and net >= cfg.min_straightness * path
            and forward
            and max(step_areas) <= cfg.max_area_ratio * min(step_areas)
            and float(np.mean(step_areas)) >= cfg.min_object_area_pct / 100.0 * w * h
        )
        if not coherent:
            in_place += 1
            continue

        centres = _reconstruct_centres(steps, mids)
        f_idx = sorted(centres)
        pts = [centres[f] for f in f_idx]
        region_mask = _dilate(np.isin(labels, regions))
        if not _verify_motion(
            aligned[f_idx[0]], aligned[n - 1], pts[0], pts[-1], region_mask, cfg, camera_moved
        ):
            in_place += 1
            continue
        dx, dy = pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]
        travelled = sum(math.hypot(pts[k][0] - pts[k - 1][0], pts[k][1] - pts[k - 1][1]) for k in range(1, len(pts)))
        trend, notes = _speed_profile(steps, mids, w)
        if steps[0] > 0:
            notes.append(f"前 {steps[0] + 1} 帧静止，之后才起步")
        moving_at_end = steps[-1] == steps_n - 1
        if not moving_at_end:
            notes.append(f"第 {steps[-1] + 2} 帧之后停住")
        track = ObjectTrack(
            id=0,
            frames=f_idx,
            points_pct=[(x / w * 100.0, y / h * 100.0) for x, y in pts],
            area_pct=float(np.mean(step_areas)) / float(w * h) * 100.0,
            dx_pct=dx / w * 100.0,
            dy_pct=dy / h * 100.0,
            distance_pct=math.hypot(dx, dy) / w * 100.0,
            path_pct=max(travelled, math.hypot(dx, dy)) / w * 100.0,
            direction=_direction_label(dx, dy),
            position=_position_label(pts[-1][0] / w * 100.0, pts[-1][1] / h * 100.0),
            speed_trend=trend,
            notes=notes,
            moving_at_end=moving_at_end,
        )
        accepted.append((float(np.mean(step_areas)) * max(travelled, 1.0), track, regions, centres))

    flow: dict[int, FlowObject] = {}
    # Not while the camera moves: if the pan estimate is slightly off, scenery looks like movers.
    if cfg.appearance_fallback and not camera_moved and len(accepted) < cfg.max_objects:
        solved = {r for item in accepted for r in item[2]}
        open_regions = [r for r in range(1, count + 1) if r not in solved]
        region = np.isin(labels, open_regions)
        if region.mean() >= cfg.min_object_area_pct / 100.0:
            for obj in follow_patches(aligned, change, _dilate(region), min_disp):
                track = _track_from_flow(obj, w, h, n - 2)
                flow[id(track)] = obj
                weight = float(obj.mask.sum()) * max(track.path_pct / 100.0 * w, 1.0)
                accepted.append((weight, track, [], dict(zip(obj.frames, obj.points))))

    accepted.sort(key=lambda item: item[0], reverse=True)
    accepted = accepted[: cfg.max_objects]

    # Ghost masks: where an older frame differs from the newest one, the half behind the
    # motion is "the object was here" (paint it), the half ahead is "the object is here now"
    # (protect it).
    newest = aligned[n - 1]
    for new_id, (_, track, regions, centres) in enumerate(accepted, start=1):
        track.id = new_id
        obj = flow.get(id(track))
        if obj is not None:
            result._current |= obj.mask
            for i, (px, py) in zip(obj.frames[:-1], obj.points):
                sx, sy = int(round(px - obj.points[-1][0])), int(round(py - obj.points[-1][1]))
                if sx or sy:
                    differs = _pair_change(aligned[i], newest, camera_moved) > cfg.fg_threshold
                    # Paint only what the object itself showed there, not old background that the
                    # object covers now.
                    own = _pair_change(_shift_content(newest, sx, sy, np.nan), aligned[i], True) < 0.10
                    # What the newest frame shows here came along with the object: it is here now.
                    here = _pair_change(_shift_content(aligned[i], -sx, -sy, np.nan), newest, True) < 0.10
                    result._ghost[i] |= _shift_content(obj.mask, sx, sy, False) & differs & own & ~here
            continue
        region_mask = _dilate(np.isin(labels, regions))
        known = sorted(centres)
        end = centres[known[-1]]
        for i in range(n - 1):
            c_old = centres[min(known, key=lambda f: abs(f - i))]
            if math.hypot(end[0] - c_old[0], end[1] - c_old[1]) < 1.0:
                continue
            behind, ahead, _ = _split_by_motion(
                aligned[i], newest, c_old, end, region_mask, cfg.fg_threshold, camera_moved
            )
            result._ghost[i] |= behind
            result._current |= ahead

    result.tracks = [item[1] for item in accepted]
    result.in_place_regions = in_place
    result.hint = describe_tracking(result)
    return result


def describe_tracking(tracking: MotionTracking) -> str:
    """Human/VLM readable one-line summary of tracked motion."""
    parts: list[str] = []
    if tracking.camera:
        parts.append(f"镜头：{tracking.camera['hint']}")
    marks = "①②③④⑤⑥"
    for t in tracking.tracks:
        mark = marks[t.id - 1] if t.id <= len(marks) else str(t.id)
        text = f"目标{mark}（现位于{t.position}）"
        text += f"{t.direction}移动约 {t.distance_pct:.0f}% 画面宽度"
        if t.speed_trend:
            text += f"，{t.speed_trend}"
        if t.notes:
            text += "，" + "，".join(t.notes)
        parts.append(text)
    if not tracking.tracks:
        if tracking.skipped_reason:
            parts.append(tracking.skipped_reason)
        elif tracking.in_place_regions:
            parts.append("有局部变化但无明确位移方向（原地变化、刚出现或刚停住）")
        elif not tracking.camera:
            parts.append("未检测到物体位移")
    return "；".join(parts)


# --------------------------------------------------------------------------- compositing


# Same measure as WIDE_CHANGE_SPREAD, for bursts of 5+ frames: local movers cover more ground
# in a longer burst, so the bar is higher.
_WIDE_BURST_SPREAD = 0.45


def _unexplained_wide_change(frames: Sequence[Image.Image], tracking: MotionTracking) -> bool:
    """True when most of the frame changes and neither a pan nor the tracked objects explain it."""
    if len(frames) < 3:
        return False
    if tracking.camera:
        return bool(tracking.skipped_reason)  # measured after the pan was removed
    if not tracking.tracks and _change_spread(frames[-3], frames[-1]) >= WIDE_CHANGE_SPREAD:
        return True
    limit = _WIDE_BURST_SPREAD if len(frames) >= 5 else WIDE_CHANGE_SPREAD
    return _change_spread(frames[0], frames[-1], tracking.explained_mask()) >= limit


def _abrupt_step(frames: Sequence[Image.Image]) -> int | None:
    """Index of the frame after which the picture jumps to another one (a cut), or None."""
    small = [np.asarray(f.resize((64, 36), Image.Resampling.BILINEAR), dtype=np.float32) for f in frames]
    steps = [float(np.abs(a - b).mean()) / 255.0 for a, b in zip(small, small[1:])]
    k = int(np.argmax(steps))
    rest = max((s for i, s in enumerate(steps) if i != k), default=0.0)
    return k if steps[k] >= 0.10 and steps[k] >= 4.0 * rest else None


def _compose_grid(frames: Sequence[Image.Image], max_width: int | None) -> Image.Image:
    """Complete frames as numbered tiles, oldest first, left to right then top to bottom."""
    n = len(frames)
    cols = {1: 1, 2: 2, 3: 3, 4: 2, 5: 3, 6: 3, 9: 3}.get(n, 4)
    gap = 6
    w0, h0 = frames[-1].size
    total_w = max_width if (max_width and max_width > 0) else w0
    tile_w = max(32, (total_w - gap * (cols - 1)) // cols)
    tile_h = max(18, int(round(tile_w * h0 / float(w0))))
    rows = (n + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tile_w + (cols - 1) * gap, rows * tile_h + (rows - 1) * gap), (16, 16, 20))
    for i, frame in enumerate(frames):
        tile = frame.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        _label_tile(tile, str(i + 1))
        canvas.paste(tile, ((i % cols) * (tile_w + gap), (i // cols) * (tile_h + gap)))
    return canvas


def contact_sheet(images: Sequence[Image.Image], labels: Sequence[str], cols: int, size: int = 1600) -> Image.Image:
    """Equal tiles, left to right then top to bottom, each with its label in a bar above it.

    The longest side of the sheet is at most `size` pixels.
    """
    if not images:
        raise ValueError("contact_sheet needs at least one image.")
    cols = max(1, min(cols, len(images)))
    rows = (len(images) + cols - 1) // cols
    gap = 6
    bar = max(16, size // 60)
    w0, h0 = images[0].size
    scale = min((size - gap * (cols - 1)) / (cols * w0), (size - (gap + bar) * rows) / (rows * h0))
    tile_w, tile_h = max(16, int(w0 * scale)), max(16, int(h0 * scale))
    canvas = Image.new("RGB", (cols * tile_w + (cols - 1) * gap, rows * (tile_h + bar) + (rows - 1) * gap), (16, 16, 20))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(int(bar * 0.72))
    for i, (image, label) in enumerate(zip(images, labels)):
        x, y = (i % cols) * (tile_w + gap), (i // cols) * (tile_h + bar + gap)
        draw.text((x + 4, y + bar / 2), label, fill=(255, 255, 255), font=font, anchor="lm")
        canvas.paste(image.convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS), (x, y + bar))
    return canvas


def _load_font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _upsample_mask(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    img = Image.fromarray(mask.astype(np.uint8) * 255, mode="L").resize(size, Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def _draw_path(
    draw: ImageDraw.ImageDraw,
    pts: list[tuple[float, float]],
    frame_ids: list[int],
    color: tuple[int, int, int],
    scale: float,
) -> None:
    radius = max(7, int(round(9 * scale)))
    font = _load_font(max(10, int(round(13 * scale))))
    line_w = max(2, int(round(3 * scale)))
    dark = (0, 0, 0)

    draw.line(pts, fill=dark, width=line_w + 3, joint="curve")
    draw.line(pts, fill=color, width=line_w, joint="curve")

    # Arrowhead at the newest point, aligned with the last segment that actually moved.
    tip = pts[-1]
    tail = next((p for p in reversed(pts[:-1]) if math.hypot(tip[0] - p[0], tip[1] - p[1]) > 2.0), None)
    if tail is not None:
        ang = math.atan2(tip[1] - tail[1], tip[0] - tail[0])
        size = radius * 1.9
        wing = [
            (tip[0] - size * math.cos(ang - s), tip[1] - size * math.sin(ang - s)) for s in (0.45, -0.45)
        ]
        draw.polygon([tip, wing[0], wing[1]], fill=color, outline=dark)

    # Numbered dots for earlier positions (skip ones that would pile on top of each other).
    last_drawn: tuple[float, float] | None = None
    for (x, y), fid in zip(pts[:-1], frame_ids[:-1]):
        if last_drawn and math.hypot(x - last_drawn[0], y - last_drawn[1]) < radius * 1.6:
            continue
        if math.hypot(x - tip[0], y - tip[1]) < radius * 2.2:
            continue
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color, outline=dark, width=2)
        draw.text((x, y), str(fid + 1), fill=dark, font=font, anchor="mm")
        last_drawn = (x, y)


def compose_trajectory(
    frames_chronological: Sequence[Image.Image],
    config: GhostConfig | None = None,
    track_config: TrackConfig | None = None,
    annotate: bool = True,
) -> TrajectoryResult:
    """Compose 3..8 chronological frames into one trajectory image with tracked paths."""
    if not frames_chronological:
        raise ValueError("frames_chronological must contain at least one image.")
    cfg = config or GhostConfig()
    prepared = [_prepare_frame(f, cfg.max_width) for f in frames_chronological]
    size = prepared[-1].size
    prepared = [p if p.size == size else p.resize(size, Image.Resampling.LANCZOS) for p in prepared]

    tracking = track_objects(prepared, track_config)
    if cfg.adaptive and cfg.tile_on_wide_change and _unexplained_wide_change(prepared, tracking):
        # A zoom (or a busy frame) has no path to draw, and tracks found inside it are usually
        # scenery carried along by the camera: show the frames themselves instead.
        parts = [tracking.hint] if tracking.tracks else []
        jump = _abrupt_step(prepared)
        if jump is not None:
            parts.append(
                f"第 {jump + 1} 帧与第 {jump + 2} 帧之间画面突变（很可能是切镜），前后不是同一个连续镜头，请分开判断"
            )
        elif not tracking.camera and camera_steady(prepared):
            parts.append(STEADY_CAMERA_HINT)
        elif tracking.tracks:
            parts.append("上述目标之外，大部分画面也在变化，目标的位移可能是镜头运动造成的，请对比各帧判断")
        elif tracking.camera:
            parts.append(f"镜头：{tracking.camera['hint']}；{PAN_RESIDUAL_HINT}")
        else:
            parts.append(WIDE_CHANGE_HINT)
        parts.append(f"已改用 {len(prepared)} 格编号拼图，1 最早、{len(prepared)} 最新")
        tracking.hint = "；".join(parts)
        return TrajectoryResult(
            image=_compose_grid(prepared, cfg.max_width), mode_used="fallback_grid", tracking=tracking
        )
    if not tracking.tracks:
        # Nothing to draw a path for: fall back to the classic ghost of the latest frames.
        # The tracker abstained on the full burst, so the 3-frame path must not make object
        # claims either: metadata and hint have to tell the same story.
        no_resize = replace(
            cfg,
            max_width=None,
            object_hint=False,
            tile_on_wide_change=cfg.tile_on_wide_change and len(prepared) < 3,
        )
        ghost = compose_ghost_result(prepared[-cfg.window_size :], config=no_resize)
        if not tracking.camera and ghost.motion.hint:
            tracking.hint = "；".join(x for x in [tracking.hint, ghost.motion.hint] if x)
        return TrajectoryResult(image=ghost.image, mode_used=f"fallback_{ghost.mode_used}", tracking=tracking)

    n = len(prepared)
    w_full, h_full = size
    w_a, h_a = tracking._size
    ratio = w_full / float(w_a)
    canvas = np.asarray(prepared[-1], dtype=np.float32).copy()
    ghost, current = tracking._ghost, tracking._current
    assert ghost is not None and current is not None

    # Never paint a ghost over where a subject is right now.
    protect = _upsample_mask(current, size)[..., None]
    for i in range(n - 1):
        if not ghost[i].any():
            continue
        alpha_peak = 0.30 + 0.32 * (i / float(max(1, n - 2)))
        alpha = _upsample_mask(ghost[i], size)[..., None] * alpha_peak * (1.0 - protect)
        src = np.asarray(prepared[i], dtype=np.float32)
        sx, sy = tracking._shifts[i]
        if sx or sy:
            src = _shift_content(src, int(round(sx * ratio)), int(round(sy * ratio)), 0.0)
        canvas = canvas * (1.0 - alpha) + src * alpha

    image = Image.fromarray(np.clip(np.rint(canvas), 0, 255).astype(np.uint8), mode="RGB")
    if annotate:
        draw = ImageDraw.Draw(image)
        for track in tracking.tracks:
            pts = [(x / 100.0 * w_full, y / 100.0 * h_full) for x, y in track.points_pct]
            # Stop the arrow just short of the subject so the arrowhead does not hide it.
            body_r = math.sqrt(max(track.area_pct, 0.0) / 100.0 * w_full * h_full / (2.0 * math.pi))
            tail_x, tail_y = pts[-2]
            seg = math.hypot(pts[-1][0] - tail_x, pts[-1][1] - tail_y)
            if seg > 1e-6:
                back = min(body_r, seg * 0.6)
                pts[-1] = (
                    pts[-1][0] - (pts[-1][0] - tail_x) / seg * back,
                    pts[-1][1] - (pts[-1][1] - tail_y) / seg * back,
                )
            color = _TRACK_COLORS[(track.id - 1) % len(_TRACK_COLORS)]
            _draw_path(draw, pts, track.frames, color, scale=w_full / 960.0)
    return TrajectoryResult(image=image, mode_used="trajectory", tracking=tracking)


# --------------------------------------------------------------------------- continuity


# Share of changed pixels up to which a side of a cut counts as still.
_STILL_CHANGE = 0.003


def _main_motion(result: TrajectoryResult) -> tuple[str, float, float, float]:
    """Return (kind, vx, vy, speed) where the vector is percent-of-width per frame."""
    tracking = result.tracking
    w, h = tracking._size if tracking._size[0] else (16, 9)
    aspect = h / float(w)
    if tracking.tracks:
        t = tracking.tracks[0]
        if any("途中转向" in note for note in t.notes):
            return "unknown", 0.0, 0.0, 0.0  # no single direction to compare
        span = max(1, t.frames[-1] - t.frames[0])
        vx = t.dx_pct / span
        vy = t.dy_pct * aspect / span
        return "object", vx, vy, math.hypot(vx, vy)
    if tracking.camera:
        span = max(1, tracking.frame_count - 1)
        # Camera travel is opposite to how the content slides across the screen.
        vx = -tracking.camera["dx_pct"] / span
        vy = -tracking.camera["dy_pct"] * aspect / span
        return "camera", vx, vy, math.hypot(vx, vy)
    # Plenty changed but nothing could be tracked reliably: that is not the same as "still".
    if tracking.skipped_reason or tracking.change_ratio >= 0.03:
        return "unknown", 0.0, 0.0, 0.0
    return "none", 0.0, 0.0, 0.0


def _label_tile(tile: Image.Image, text: str) -> None:
    draw = ImageDraw.Draw(tile)
    font = _load_font(max(14, tile.width // 22))
    pad = max(4, tile.width // 90)
    box = draw.textbbox((0, 0), text, font=font)
    bw, bh = box[2] - box[0] + pad * 2, box[3] - box[1] + pad * 2
    draw.rectangle((pad, pad, pad + bw, pad + bh), fill=(0, 0, 0))
    draw.text((pad + bw / 2, pad + bh / 2), text, fill=(255, 255, 255), font=font, anchor="mm")


def compare_cut(
    frames_before: Sequence[Image.Image],
    frames_after: Sequence[Image.Image],
    config: GhostConfig | None = None,
    track_config: TrackConfig | None = None,
) -> CutContinuityResult:
    """Compare motion right before a cut (A) with motion right after it (B)."""
    if len(frames_before) < 3 or len(frames_after) < 3:
        raise ValueError("compare_cut needs at least 3 frames on each side of the cut.")
    cfg = config or GhostConfig()
    total_w = cfg.max_width if (cfg.max_width and cfg.max_width > 0) else 1280
    divider = 6
    tile_w = max(160, (total_w - divider) // 2)
    # Each side is already half a picture: a grid inside it would be too small to read.
    tile_cfg = replace(cfg, max_width=tile_w, tile_on_wide_change=False)

    before = compose_trajectory(frames_before, tile_cfg, track_config)
    after = compose_trajectory(frames_after, tile_cfg, track_config)

    tiles = []
    for res in (before, after):
        im = res.image
        if im.width != tile_w:
            im = im.resize((tile_w, max(1, int(round(im.height * tile_w / float(im.width))))), Image.Resampling.LANCZOS)
        tiles.append(im.copy())
    tile_h = max(t.height for t in tiles)
    canvas = Image.new("RGB", (tile_w * 2 + divider, tile_h), (16, 16, 20))
    for i, (tile, name) in enumerate(zip(tiles, ("A", "B"))):
        _label_tile(tile, name)
        canvas.paste(tile, (i * (tile_w + divider), (tile_h - tile.height) // 2))

    kind_a, ax, ay, sa = _main_motion(before)
    kind_b, bx, by, sb = _main_motion(after)
    details: dict = {
        "before_kind": kind_a,
        "after_kind": kind_b,
        "before_speed_pct_per_frame": round(sa, 2),
        "after_speed_pct_per_frame": round(sb, 2),
    }
    names = {"object": "物体运动", "camera": "纯运镜", "none": "基本静止"}

    # "Starts" and "stops" need a side that is really still. Movement too small or too complex
    # to track is not stillness.
    if (kind_a == "none") != (kind_b == "none"):
        if kind_a == "none" and before.tracking.change_ratio >= _STILL_CHANGE:
            kind_a = details["before_kind"] = "unknown"
        if kind_b == "none" and after.tracking.change_ratio >= _STILL_CHANGE:
            kind_b = details["after_kind"] = "unknown"

    if "unknown" in (kind_a, kind_b):
        sides = "、".join(name for name, kind in (("切前", kind_a), ("切后", kind_b)) if kind == "unknown")
        verdict = "unclear"
        hint = f"{sides}画面有变化但无法可靠追踪主体，方向衔接请直接看图判断"
    elif kind_a == "none" and kind_b == "none":
        verdict, hint = "no_motion", "切镜前后都没有明显运动，无法比较方向"
    elif kind_a == "none":
        verdict, hint = "motion_starts", f"切前基本静止，切后出现{names[kind_b]}"
    elif kind_b == "none":
        verdict, hint = "motion_stops", f"切前为{names[kind_a]}，切后基本静止（动作被切断）"
    elif kind_a != kind_b:
        verdict, hint = "different_kind", f"切前为{names[kind_a]}，切后为{names[kind_b]}，方向不直接可比"
    else:
        cos = (ax * bx + ay * by) / max(1e-6, sa * sb)
        angle = math.degrees(math.acos(max(-1.0, min(1.0, cos))))
        details["angle_deg"] = round(angle, 0)
        dir_a = _direction_label(ax, ay)
        dir_b = _direction_label(bx, by)
        subject = "运镜" if kind_a == "camera" else "主体"
        if angle <= 60.0:
            verdict, hint = "consistent", f"{subject}方向衔接一致（切前{dir_a}，切后{dir_b}）"
        elif angle >= 120.0:
            flipped = ax * bx < 0 and abs(ax) > abs(ay) * 0.5 and abs(bx) > abs(by) * 0.5
            extra = "，左右方向反转，可能越轴" if flipped else ""
            verdict, hint = "reversed", f"{subject}方向相反（切前{dir_a}，切后{dir_b}）{extra}"
        else:
            verdict, hint = "changed", f"{subject}方向改变（切前{dir_a}，切后{dir_b}）"
        if min(sa, sb) > 1e-6:
            speed_ratio = sb / sa
            details["speed_ratio"] = round(speed_ratio, 2)
            if speed_ratio >= 2.0:
                hint += f"；切后速度约为切前的 {speed_ratio:.1f} 倍（速度突变）"
            elif speed_ratio <= 0.5:
                hint += f"；切后速度降到切前的 {speed_ratio:.1f} 倍（速度突变）"

    return CutContinuityResult(
        image=canvas, verdict=verdict, hint=hint, before=before, after=after, details=details
    )
