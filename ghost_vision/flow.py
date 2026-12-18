"""Appearance-based motion tracking for objects the change-centroid tracker cannot follow.

The main tracker in `trajectory.py` reads direction from the centroid of *changed pixels*.
That is exact for a rigid mover, but drawn animation breaks its assumptions: poses are held for
two or three frames, objects spin and deform while they move, and motion eases in from rest, so
the changed area jumps around even though the eye sees one clear movement.

Here small textured patches of the newest frame are followed backwards from pose to pose by
matching their pixels. A patch counts only when every match is good, clearly better than
"it did not move", and leads back to where it started. Neighbouring patches that travel
together form one object. Flat colour areas and flicker give no reliable match and are dropped.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from PIL import Image

# Patch radius and spacing in analysis pixels (frames are analysed at 320 px width).
_RADIUS = 6
_GRID = 4
# Smallest "cornerness" (squared grey levels) at which a patch can be located reliably.
_MIN_CORNER = 12.0
# Search reach per pose change, as a share of the frame width.
_REACH = 0.14
# Worst accepted mean abs difference (0..1) of a matched patch.
_MAX_MATCH_ERR = 0.075
# A moving match must cut the "did not move" error at least to this share.
_MAX_MATCH_RATIO = 0.55
# Matching there and back must end within this many pixels of the start.
_ROUND_TRIP_PX = 3.0
# Patches matched in one matrix product.
_CHUNK = 64
# Smallest number of patches that make an object.
_MIN_PATCHES = 8
# A second place that fits nearly as well (error within this factor) makes a match ambiguous.
_AMBIGUITY = 0.85
# At most this many patches are followed; larger regions are sampled more coarsely.
_MAX_PATCHES = 400


@dataclass
class FlowObject:
    """A group of patches that moved together (analysis pixels)."""

    frames: list[int]
    points: list[tuple[float, float]]
    # Object pixels in the newest frame.
    mask: np.ndarray
    # Steps (frame i -> i+1) in which the object moved.
    moving_steps: list[int]


def _box_mean(arr: np.ndarray, r: int) -> np.ndarray:
    """Mean over a (2r+1)^2 window; borders use the edge value."""
    p = np.pad(arr, ((r + 1, r), (r + 1, r)), mode="edge").astype(np.float64)
    c = p.cumsum(axis=0).cumsum(axis=1)
    k = 2 * r + 1
    return ((c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)).astype(np.float32)


def _cornerness(gray: np.ndarray, r: int) -> np.ndarray:
    """Smaller eigenvalue of the local gradient matrix: high only where a patch can be located
    in both directions (a straight edge or a flat fill scores near zero)."""
    gy, gx = np.gradient(gray)
    a, b, c = _box_mean(gx * gx, r), _box_mean(gy * gy, r), _box_mean(gx * gy, r)
    return (a + b) / 2.0 - np.sqrt(((a - b) / 2.0) ** 2 + c * c)


def camera_steady(frames: Sequence[Image.Image]) -> bool:
    """True when detailed scenery stayed exactly in place all over the frame.

    A zoom, pan or shake moves every detail. If many separate parts of the picture still hold
    their detail pixel for pixel, the camera stands still and the subjects are what moves.
    Measured on real clips (6 frames): zooms and drones reach at most 0.19 of the cells,
    fixed-camera animation is mostly above 0.26.
    """
    w0, h0 = frames[-1].size
    size = (320, max(36, int(round(h0 * 320 / float(w0)))))
    stack = np.stack(
        [np.asarray(f.convert("RGB").resize(size, Image.Resampling.BILINEAR), dtype=np.float32) for f in frames]
    )
    gray = stack[-1] @ np.asarray([0.299, 0.587, 0.114], dtype=np.float32)
    detail = _cornerness(gray, 3) >= 30.0
    still = (np.abs(stack - stack[-1]).mean(axis=3).max(axis=0) / 255.0 < 0.03) & detail
    h, w = detail.shape
    cells: list[bool] = []
    border: list[bool] = []
    corners: set[tuple[bool, bool]] = set()
    for y in range(6):
        for x in range(8):
            cell = np.s_[y * h // 6 : (y + 1) * h // 6, x * w // 8 : (x + 1) * w // 8]
            if detail[cell].mean() <= 0.15:
                continue
            held = bool(still[cell].sum() > 0.85 * detail[cell].sum())
            cells.append(held)
            if y in (0, 5) or x in (0, 7):
                border.append(held)
                if held:
                    corners.add((y >= 3, x >= 4))
    # In a tracking shot the subject in the middle holds still while the scenery slides by, so
    # the border has to hold as well. A slow zoom barely shows within three frames, hence the
    # higher bar for short bursts.
    share = 0.25 if len(frames) >= 5 else 0.5
    return (
        len(cells) >= 20 and sum(cells) >= share * len(cells)
        and len(border) >= 10 and sum(border) >= 0.4 * len(border) and len(corners) >= 3
    )


def _halve(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[0] // 2 * 2, img.shape[1] // 2 * 2
    x = img[:h, :w]
    return (x[0::2, 0::2] + x[1::2, 0::2] + x[0::2, 1::2] + x[1::2, 1::2]) / 4.0


def _windows(img: np.ndarray, r: int) -> np.ndarray:
    """View of every (2r+1)^2 patch of `img`, indexed by its centre: (h, w, 3, k, k)."""
    padded = np.pad(img, ((r, r), (r, r), (0, 0)), mode="edge")
    return np.lib.stride_tricks.sliding_window_view(padded, (2 * r + 1, 2 * r + 1), axis=(0, 1))


class _Frame:
    """One frame prepared for matching: full-size patches plus half-size descriptors."""

    def __init__(self, img: np.ndarray):
        self.full = _windows(img, _RADIUS)
        half = _halve(img) / 255.0
        self.h2, self.w2 = half.shape[:2]
        desc = _windows(half, _RADIUS // 2)
        self.desc = np.ascontiguousarray(desc.reshape(self.h2 * self.w2, -1))
        self.norm = np.einsum("ij,ij->i", self.desc, self.desc)


def _coarse(src: _Frame, dst: _Frame, xs: np.ndarray, ys: np.ndarray, reach: int, top: int) -> np.ndarray:
    """Best `top` destinations (full-size pixel offsets) per patch: (top, n, 2).

    Squared differences against every position are one matrix product, so the search is
    exhaustive at half size and still takes only a few milliseconds.
    """
    if len(xs) > _CHUNK:  # neighbouring patches share a small search box; all of them do not
        parts = [
            _coarse(src, dst, xs[k : k + _CHUNK], ys[k : k + _CHUNK], reach, top) for k in range(0, len(xs), _CHUNK)
        ]
        return np.concatenate(parts, axis=1)
    n, m = len(xs), max(1, reach // 2)
    cx, cy = np.minimum(xs // 2, src.w2 - 1), np.minimum(ys // 2, src.h2 - 1)
    x0, x1 = max(0, int(cx.min()) - m), min(dst.w2, int(cx.max()) + m + 1)
    y0, y1 = max(0, int(cy.min()) - m), min(dst.h2, int(cy.max()) + m + 1)
    rows = (np.arange(y0, y1)[:, None] * dst.w2 + np.arange(x0, x1)[None, :]).ravel()
    a = src.desc[cy * src.w2 + cx]
    cost = dst.norm[rows][None, :] - 2.0 * (a @ dst.desc[rows].T)
    gx, gy = rows % dst.w2, rows // dst.w2
    cost[(gx[None, :] - cx[:, None]) ** 2 + (gy[None, :] - cy[:, None]) ** 2 > m * m] = np.inf
    out = np.empty((top, n, 2), dtype=int)
    shape = (n, y1 - y0, x1 - x0)
    grid, who = cost.reshape(shape), np.arange(n)
    for k in range(top):
        j = np.argmin(cost, axis=1)
        out[k, :, 0], out[k, :, 1] = (gx[j] - cx) * 2, (gy[j] - cy) * 2
        if k + 1 < top:  # look for a separate candidate, not the neighbour of this one
            jy, jx = j // shape[2], j % shape[2]
            for oy in (-1, 0, 1):
                for ox in (-1, 0, 1):
                    grid[who, np.clip(jy + oy, 0, shape[1] - 1), np.clip(jx + ox, 0, shape[2] - 1)] = np.inf
    return out


def _match(
    src: _Frame, dst: _Frame, xs: np.ndarray, ys: np.ndarray, reach: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Where did the patches of `src` at (xs, ys) go in `dst`?

    Returns (dx, dy, match error, error without moving); errors are mean abs differences.
    The error is infinite where a clearly different place fits about as well (stripes, tiles,
    rows of text): the patch then says nothing about direction.
    """
    h, w = dst.full.shape[:2]
    n = len(xs)
    ref = src.full[ys, xs]
    still = np.abs(dst.full[ys, xs] - ref).mean(axis=(1, 2, 3)) / 255.0
    best = still.copy()
    bx, by = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
    found: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for base in _coarse(src, dst, xs, ys, reach, top=3):
        local, lx, ly = np.full(n, np.inf, dtype=np.float32), np.zeros(n, dtype=int), np.zeros(n, dtype=int)
        for oy in (-1, 0, 1):
            for ox in (-1, 0, 1):
                dx, dy = base[:, 0] + ox, base[:, 1] + oy
                tx, ty = xs + dx, ys + dy
                ok = np.nonzero((tx >= 0) & (ty >= 0) & (tx < w) & (ty < h))[0]
                err = np.full(n, np.inf, dtype=np.float32)
                err[ok] = np.abs(dst.full[ty[ok], tx[ok]] - ref[ok]).mean(axis=(1, 2, 3)) / 255.0
                better = err < local
                local[better], lx[better], ly[better] = err[better], dx[better], dy[better]
        found.append((local, lx, ly))
        better = local < best
        best[better], bx[better], by[better] = local[better], lx[better], ly[better]
    ambiguous = np.zeros(n, dtype=bool)
    for local, lx, ly in found:
        elsewhere = np.hypot(lx - bx, ly - by) > _RADIUS
        ambiguous |= elsewhere & (local * _AMBIGUITY <= best + 0.002)
    return bx, by, np.where(ambiguous & ((bx != 0) | (by != 0)), np.inf, best), still


def follow_patches(
    frames: np.ndarray, change: np.ndarray, region: np.ndarray, min_disp: float
) -> list[FlowObject]:
    """Objects moving inside `region`, from aligned RGB frames (n, h, w, 3), oldest first.

    `change[i]` marks the pixels that differ between frame i and i+1.
    """
    n, h, w = frames.shape[:3]
    # Banners have no room for a patch; very tall captures would need too much memory.
    if h < 4 * _RADIUS or w < 4 * _RADIUS or h > 2.5 * w:
        return []
    frames = np.nan_to_num(frames, nan=0.0)
    region_change = [int((change[i] & region).sum()) for i in range(n - 1)]
    # Held poses: nothing to match between identical frames, the object simply stays put.
    active = [i for i in range(n - 1) if region_change[i] >= 5]
    if len(active) < 2:
        return []

    gray = frames[-1] @ np.asarray([0.299, 0.587, 0.114], dtype=np.float32)
    corner = _cornerness(gray, _RADIUS)
    usable = region & (corner >= _MIN_CORNER)
    for grid in (_GRID, _GRID + 2, _GRID * 2, _GRID * 3):
        gy, gx = np.mgrid[_RADIUS : h - _RADIUS : grid, _RADIUS : w - _RADIUS : grid]
        keep = usable[gy, gx]
        xs0, ys0 = gx[keep], gy[keep]
        if len(xs0) <= _MAX_PATCHES:
            break
    if len(xs0) < _MIN_PATCHES:
        return []

    prepared: dict[int, _Frame] = {}
    reach = max(6, int(round(_REACH * w)))
    count = len(xs0)
    pos = np.full((n, count, 2), np.nan, dtype=np.float32)
    pos[n - 1, :, 0], pos[n - 1, :, 1] = xs0, ys0
    alive = np.ones(count, dtype=bool)
    for i in range(n - 2, -1, -1):
        pos[i, alive] = pos[i + 1, alive]
        if i not in active or not alive.any():
            continue
        # Only the two frames being compared are kept.
        prepared = {k: prepared.get(k) or _Frame(frames[k]) for k in (i, i + 1)}
        idx = np.nonzero(alive)[0]
        px, py = pos[i + 1, idx, 0].astype(int), pos[i + 1, idx, 1].astype(int)
        dx, dy, err, still = _match(prepared[i + 1], prepared[i], px, py, reach)
        moved = (dx != 0) | (dy != 0)
        # A tiny gain over standing still is noise, not motion.
        stay = moved & (still <= 0.012)
        dx[stay], dy[stay], err[stay] = 0, 0, still[stay]
        moved &= ~stay
        good = err <= _MAX_MATCH_ERR
        good &= ~moved | (err <= _MAX_MATCH_RATIO * still)
        if (good & moved).any():
            j = np.nonzero(good & moved)[0]
            back = _coarse(prepared[i], prepared[i + 1], px[j] + dx[j], py[j] + dy[j], reach, top=1)[0]
            good[j] &= np.hypot(back[:, 0] + dx[j], back[:, 1] + dy[j]) <= _ROUND_TRIP_PX
        lost = idx[~good]
        pos[i, lost] = np.nan
        alive[lost] = False
        ok = idx[good]
        pos[i, ok, 0] = px[good] + dx[good]
        pos[i, ok, 1] = py[good] + dy[good]

    return _group(pos, xs0, ys0, grid, (h, w), min_disp)


def _fans_out(place: np.ndarray, shift: np.ndarray) -> bool:
    """True when the movement points to all sides, straight away from (or towards) one point."""
    angle = np.arctan2(shift[:, 1], shift[:, 0])
    sectors = np.bincount(((angle + math.pi) / (2 * math.pi) * 8).astype(int) % 8, minlength=8)
    if int((sectors >= max(2, 0.04 * len(shift))).sum()) < 5:
        return False
    unit = shift / np.hypot(*shift.T)[:, None]
    # The centre lies on the line of every movement: unit x (place - centre) = 0.
    design = np.stack([-unit[:, 1], unit[:, 0]], axis=1)
    centre = np.linalg.lstsq(design, unit[:, 0] * place[:, 1] - unit[:, 1] * place[:, 0], rcond=None)[0]
    away = place - centre
    cosine = (unit * away).sum(axis=1) / np.maximum(np.hypot(*away.T), 1e-6)
    return bool(max((cosine >= 0.85).mean(), (cosine <= -0.85).mean()) >= 0.7)


def _turns_or_scales(pos: np.ndarray, ids: np.ndarray, whole: bool) -> bool:
    """True when the patches rotate around or spread from a point among themselves.

    That is a zoom, a roll, a wheel or a growing shape: every part moves its own way and no
    part is an object with a direction. A spinning object that also travels has its fixed
    point outside itself and is kept.
    """
    if len(ids) < _MIN_PATCHES:
        return False
    # Oldest frame in which at least half of the patches are still followed.
    seen = (~np.isnan(pos[:, ids, 0])).sum(axis=1)
    start = int(np.argmax(seen >= 0.5 * len(ids)))
    ids = ids[~np.isnan(pos[start, ids, 0])]
    old, new = pos[start, ids].astype(np.float64), pos[-1, ids].astype(np.float64)
    shift = new - old
    use = np.hypot(*shift.T) >= 1.0
    old, shift = old[use], shift[use]
    if len(old) < _MIN_PATCHES:
        return False
    if _fans_out(old, shift):
        return True
    # shift = t + [[s, -r], [r, s]] @ place; refit once without the worst third.
    place = old - old.mean(axis=0)
    keep = np.ones(len(old), dtype=bool)
    for _ in range(2):
        p, d = place[keep], shift[keep]
        zero, one = np.zeros(len(p)), np.ones(len(p))
        design = np.concatenate(
            [np.stack([one, zero, p[:, 0], -p[:, 1]], axis=1), np.stack([zero, one, p[:, 1], p[:, 0]], axis=1)]
        )
        tx, ty, s, r = np.linalg.lstsq(design, np.concatenate([d[:, 0], d[:, 1]]), rcond=None)[0]
        fitted = np.stack([tx + s * place[:, 0] - r * place[:, 1], ty + r * place[:, 0] + s * place[:, 1]], axis=1)
        miss = np.hypot(*(shift - fitted).T)
        keep = miss <= np.quantile(miss, 0.67)
    size = np.hypot(*shift.T)
    if np.mean(miss <= np.maximum(1.5, 0.25 * size)) < 0.6:
        return False
    # How much of the movement is the turning or scaling, and where is its still point?
    swing = math.hypot(s, r)
    extent = float(np.hypot(*place.T).max())
    if swing * extent < 1.5:
        return False
    fixed = np.linalg.solve(np.array([[s, -r], [r, s]]), -np.array([tx, ty]))
    if math.hypot(*fixed) > (1.8 if whole else 1.0) * extent:
        return False
    if whole:
        # Two rigid objects moving apart also fit this model; there, neighbours move alike.
        near = np.abs(place[:, None] - place[None]).max(axis=2) <= 0.35 * extent
        dp = place[:, None] - place[None]
        ds = shift[:, None] - shift[None]
        weight = float((dp[near] ** 2).sum())
        inner_s = float((dp[near] * ds[near]).sum()) / max(weight, 1e-9)
        inner_r = float((dp[..., 0] * ds[..., 1] - dp[..., 1] * ds[..., 0])[near].sum()) / max(weight, 1e-9)
        return inner_s * s + inner_r * r >= 0.5 * swing * swing
    return True


def _close(mask: np.ndarray, r: int) -> np.ndarray:
    """Fill gaps up to 2r wide: flat colour inside an object gives no patches of its own."""
    p = np.pad(mask, 2 * r)
    grown = _box_mean(p.astype(np.float32), r) > 1e-4
    closed = _box_mean((~grown).astype(np.float32), r) <= 1e-4
    return closed[2 * r : -2 * r, 2 * r : -2 * r]


def _group(
    pos: np.ndarray, xs0: np.ndarray, ys0: np.ndarray, grid: int, size: tuple[int, int], min_disp: float
) -> list[FlowObject]:
    """Join neighbouring patches that travel together into objects."""
    n = len(pos)
    h, w = size
    step = np.hypot(*np.moveaxis(np.diff(pos, axis=0), 2, 0))
    path = np.nansum(step, axis=0)
    moving = np.nan_to_num(step) >= 1.0
    ids = np.nonzero((path >= min_disp) & (moving.sum(axis=0) >= 2))[0]
    if len(ids) < _MIN_PATCHES:
        return []

    if _turns_or_scales(pos, np.nonzero((path >= 1.5) & (moving.sum(axis=0) >= 1))[0], whole=True):
        return []
    rel = pos[:, ids] - pos[-1, ids][None]  # movement only, whatever the place
    first = np.argmax(~np.isnan(rel[:, :, 0]), axis=0)
    px, py, trip = xs0[ids], ys0[ids], path[ids]
    # Parts of one drawn object are often separated by flat colour that cannot be matched.
    link = max(3 * grid, int(round(0.06 * w)))
    label = np.full(len(ids), -1)
    groups: list[np.ndarray] = []
    for seed in range(len(ids)):
        if label[seed] >= 0:
            continue
        label[seed] = len(groups)
        stack, members = [seed], [seed]
        while stack:
            i = stack.pop()
            near = np.nonzero((label < 0) & (np.abs(px - px[i]) <= link) & (np.abs(py - py[i]) <= link))[0]
            if not len(near):
                continue
            gap = np.hypot(*np.moveaxis(rel[:, near] - rel[:, i : i + 1], 2, 0))
            shared = n - np.maximum(first[near], first[i])
            same = (shared >= 3) & (np.nanmax(gap, axis=0) <= 2.0 + 0.2 * np.minimum(trip[near], trip[i]))
            for j in near[same].tolist():
                label[j] = len(groups)
                stack.append(j)
                members.append(j)
        groups.append(np.asarray(members))

    out: list[FlowObject] = []
    for m in groups:
        if len(m) < _MIN_PATCHES:
            continue
        # Start at the oldest frame that most of the object can be followed back to.
        seen = (~np.isnan(rel[:, m, 0])).sum(axis=1)
        start = int(np.argmax(seen >= max(_MIN_PATCHES, 0.5 * len(m))))
        m = m[~np.isnan(rel[start, m, 0])]
        if n - start < 3 or len(m) < _MIN_PATCHES:
            continue
        centre = np.median(rel[start:, m], axis=1)
        hops = np.hypot(*np.diff(centre, axis=0).T)
        net = math.hypot(float(centre[0, 0]), float(centre[0, 1]))
        # One object moves as one: the patches must agree with the common path.
        spread = np.median(np.hypot(*np.moveaxis(rel[start:, m] - centre[:, None], 2, 0)), axis=1)
        moves = [start + k for k, d in enumerate(hops.tolist()) if d >= 1.0]
        if net < min_disp or len(moves) < 2 or float(spread.max()) > 1.5 + 0.2 * float(hops.sum()):
            continue
        # Swinging back: the net direction would contradict what the object is doing now.
        along = -(centre @ centre[0]) / net
        if float(along.max() - along[-1]) > 0.35 * net or _turns_or_scales(pos[start:], ids[m], whole=False):
            continue
        # Anchor on the object's centre now, so the path ends on the object.
        ax, ay = float(px[m].mean()), float(py[m].mean())
        points = [(ax + float(cx), ay + float(cy)) for cx, cy in centre]
        mask = np.zeros((h, w), dtype=bool)
        for x, y in zip(px[m].tolist(), py[m].tolist()):
            mask[max(0, y - grid) : y + grid + 1, max(0, x - grid) : x + grid + 1] = True
        mask = _close(mask, 2 * grid)
        out.append(FlowObject(list(range(start, n)), points, mask, moves))
    return out
