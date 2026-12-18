"""Core temporal motion-ghosting compositor (Ghost Vision v0.2.0).

Supports:
1. Motion-Diff Trail mode (`mode="diff"`, default in v0.2):
   - Keeps static background/UI and the newest moving subject crisp and solid.
   - Paints vivid cool-cyan (t-2) -> soft-violet (t-1) -> 100% solid (t0) trails
     on genuinely moving regions, with automatic crisp fallback for full-frame camera pans.
2. Classic Blend mode (`mode="blend"`):
   - Weighted alpha-blending (default 55% / 30% / 15%) with oldest-layer blur & optional tint.
3. 3-Tier Adaptive Routing (`adaptive=True`):
   - Static scene -> 100% pure crisp latest frame
   - Continuous motion -> Ghost trail (diff or blend)
   - Hard scene cut / extreme whip-pan -> 1x3 horizontal contact strip [t-2 | t-1 | t0]
4. Fast (~1-2ms) 2D FFT phase-correlation motion hint (`MotionAnalysis`).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from typing import Literal, Sequence

import numpy as np
from PIL import Image, ImageFilter

VLM_SYSTEM_PROMPT_ZH = (
    "你看到的图片经过了「Ghost Vision 时序残影」处理，用来在单张图里表达连续动作：\n"
    "- 画面主体与静止背景（UI/文字）保持 100% 清晰实色，代表「当前最新帧」（新来的）；\n"
    "- 运动物体的尾迹保留物体原本颜色，按时间由远到近呈现「淡且虚化的远残影（t-2）→ 半透明近残影（t-1）→ 清晰实色本体（现在 t0）」；\n"
    "- 若遇到硬切镜头、剧烈跳变，或大部分画面都在变（如镜头推拉），画面会自动切换为「左→中→右 1×3 横排三连格」，"
    "每格是一帧完整画面（最左最早，最右最新），没有残影，请逐格对比；\n"
    "- 如附带 motion_hint 字段，请结合其中的数学位移方向一起判断，不要把残影误判成多个独立物体。"
)

VLM_SYSTEM_PROMPT_EN = (
    "This image was processed by Ghost Vision to encode short-horizon motion into a single frame:\n"
    "- Static background/UI and the current moving subject stay sharp and solid (present, t0);\n"
    "- Moving trails preserve original object color and fade chronologically: "
    "faint blurred ghost (oldest t-2) -> semi-transparent ghost (previous t-1) -> solid crisp subject (now t0);\n"
    "- On hard scene cuts, extreme whip-pans, or when most of the frame changes (e.g. a camera push-in), it "
    "automatically switches to a left-to-right 1x3 strip of complete frames (leftmost oldest, rightmost newest) "
    "without any ghosts: compare the tiles;\n"
    "- Combine visual trails with any provided `motion_hint` text, and do not treat trails as duplicate objects."
)

GhostMode = Literal["diff", "blend"]


@dataclass
class MotionAnalysis:
    """Lightweight mathematical motion summary computed from consecutive frames."""

    change_intensity: float
    local_peak: float
    dx_pct: float
    dy_pct: float
    pan_ratio: float
    static_regions: list[str] = field(default_factory=list)
    active_regions: list[str] = field(default_factory=list)
    hint: str = ""
    # Object-level tracks (direction per moving object), filled when 3+ frames are available.
    objects: list[dict] = field(default_factory=list)
    # Share of the frame's cells (16x9 grid) that changed, and whether that is most of the picture
    # rather than one small object. A push-in changes little per pixel but does so everywhere.
    change_spread: float = 0.0
    wide_change: bool = False

    def to_dict(self) -> dict:
        return {
            "change_intensity": round(self.change_intensity, 4),
            "local_peak": round(self.local_peak, 4),
            "dx_pct": round(self.dx_pct, 2),
            "dy_pct": round(self.dy_pct, 2),
            "pan_ratio": round(self.pan_ratio, 3),
            "static_regions": self.static_regions,
            "active_regions": self.active_regions,
            "hint": self.hint,
            "objects": self.objects,
            "change_spread": round(self.change_spread, 3),
            "wide_change": self.wide_change,
        }


@dataclass
class GhostFrameResult:
    """Composed image plus adaptive routing and motion analysis metadata."""

    image: Image.Image
    mode_used: str
    scene_cut: bool
    motion: MotionAnalysis


@dataclass
class GhostConfig:
    """Configuration for temporal motion-ghosting."""

    # Compositing mode: "diff" (v0.2 crisp subject + cyan/violet trails) or "blend" (55/30/15).
    mode: GhostMode = "diff"
    # Enable 3-tier adaptive routing (static -> pure frame, cut -> 1x3 strip, normal -> ghost).
    adaptive: bool = True
    # Mean abs diff below which frames may be static (also gated by local_static_threshold).
    static_threshold: float = 0.015
    # Local 3x3 peak diff threshold so small moving objects (e.g. 40px ball) are never dropped as static.
    local_static_threshold: float = 0.09
    # Mean abs diff above which a hard scene cut / extreme whip-pan is detected.
    scene_cut_threshold: float = 0.32
    # In adaptive mode, emit a 1x3 horizontal strip on hard cuts instead of dropping history.
    strip_on_scene_cut: bool = True
    # In adaptive mode, emit the plain frames side by side (1x3 strip, or a numbered grid for
    # trajectories) when most of the frame changes and no direction can be computed, e.g. zooms.
    tile_on_wide_change: bool = True
    # Add per-object direction (from ghost_vision.trajectory) to motion_hint when 3+ frames exist.
    object_hint: bool = True

    # Classic blend mode weights ordered NEWEST -> OLDEST (default: 55% / 30% / 15%).
    weights: tuple[float, ...] = (0.55, 0.30, 0.15)
    # Gaussian blur radius ordered NEWEST -> OLDEST (only softly blur oldest ghost by default).
    blur_radii: tuple[float, ...] = (0.0, 0.0, 1.2)
    # Optional RGB gain & additive lift applied to oldest frame in "blend" mode.
    enable_tint: bool = False
    oldest_tint_rgb: tuple[float, float, float] = (0.92, 1.0, 1.12)
    oldest_tint_offset: tuple[float, float, float] = (0.0, 0.0, 6.0)

    # Diff mode thresholds (0.11 filters H.264 compression jitter on static high-contrast text).
    diff_threshold: float = 0.11
    global_pan_ratio: float = 0.55

    # Resize frame width if larger than max_width (None or <=0 disables resizing).
    max_width: int | None = 960
    # Output image encoding settings.
    output_format: str = "JPEG"
    jpeg_quality: int = 85

    def __post_init__(self) -> None:
        if self.mode not in ("diff", "blend"):
            raise ValueError(f"Unsupported mode: {self.mode!r}. Expected 'diff' or 'blend'.")
        if not self.weights or any(w < 0 for w in self.weights) or sum(self.weights) <= 0:
            raise ValueError("weights must contain non-negative numbers with a positive sum.")
        if len(self.blur_radii) < len(self.weights):
            last_blur = self.blur_radii[-1] if self.blur_radii else 0.0
            self.blur_radii = tuple(self.blur_radii) + (last_blur,) * (
                len(self.weights) - len(self.blur_radii)
            )

    @property
    def window_size(self) -> int:
        return len(self.weights)


def _prepare_frame(frame: Image.Image, max_width: int | None) -> Image.Image:
    """Convert frame to RGB and optionally downscale preserving aspect ratio."""
    img = frame.convert("RGB")
    if max_width and max_width > 0 and img.width > max_width:
        scale = max_width / float(img.width)
        new_height = max(1, int(round(img.height * scale)))
        img = img.resize((max_width, new_height), Image.Resampling.LANCZOS)
    return img


def _frame_diff(a: np.ndarray, b: np.ndarray) -> float:
    """Compute normalized mean absolute pixel difference in [0, 1]."""
    if a.shape != b.shape:
        return 1.0
    return float(np.mean(np.abs(a - b)) / 255.0)


def _apply_tint(
    arr: np.ndarray,
    rgb_gain: tuple[float, float, float],
    rgb_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    gain = np.asarray(rgb_gain, dtype=np.float32).reshape((1, 1, 3))
    offset = np.asarray(rgb_offset, dtype=np.float32).reshape((1, 1, 3))
    return np.clip(arr * gain + offset, 0.0, 255.0)


def _phase_correlation_shift(prev_gray: np.ndarray, curr_gray: np.ndarray) -> tuple[float, float]:
    """Estimate global (dx, dy) pixel shift from prev -> curr via 2D FFT phase correlation.

    Positive dx means image content moved RIGHT (camera likely panned LEFT).
    Positive dy means image content moved DOWN (camera likely tilted UP).
    """
    h, w = prev_gray.shape
    # Remove DC mean and apply Hanning window to avoid border wrap-around artifacts.
    wy = np.hanning(h).astype(np.float32)
    wx = np.hanning(w).astype(np.float32)
    window = np.outer(wy, wx)

    a = (prev_gray - float(np.mean(prev_gray))) * window
    b = (curr_gray - float(np.mean(curr_gray))) * window

    fa = np.fft.rfft2(a)
    fb = np.fft.rfft2(b)
    cross = fb * np.conj(fa)
    mag = np.abs(cross)
    # Regularize denominator to stay numerically stable on flat frames.
    r = cross / (mag + 1e-6)
    corr = np.fft.irfft2(r, s=(h, w))

    peak_idx = int(np.argmax(corr))
    py, px = divmod(peak_idx, w)
    dx = float(px - w) if px > w // 2 else float(px)
    dy = float(py - h) if py > h // 2 else float(py)
    return dx, dy


def _local_box_peak(diff_map: np.ndarray) -> float:
    """Compute max of 3x3 local average diff so isolated 1px noise is ignored while small objects stand out."""
    if diff_map.shape[0] < 3 or diff_map.shape[1] < 3:
        return float(np.max(diff_map))
    acc = (
        diff_map[:-2, :-2]
        + diff_map[:-2, 1:-1]
        + diff_map[:-2, 2:]
        + diff_map[1:-1, :-2]
        + diff_map[1:-1, 1:-1]
        + diff_map[1:-1, 2:]
        + diff_map[2:, :-2]
        + diff_map[2:, 1:-1]
        + diff_map[2:, 2:]
    ) / 9.0
    return float(np.max(acc))


# Cells changed at 0.05 over a 3-frame window. On 302 bursts of real footage, steady shots stay
# below 0.19 in three cases out of four while push-ins and pull-outs start at about 0.35.
WIDE_CHANGE_SPREAD = 0.30
WIDE_CHANGE_HINT = (
    "大部分画面都在变化，不是单个小目标：可能是镜头推拉、旋转，或多处同时在动，"
    "计算无法判断是哪一种，请对比各帧判断"
)

# Same amount of change, but detailed scenery all over the frame did not move at all.
STEADY_CAMERA_HINT = "镜头基本没动，是画面里的人物或物体在大幅动作，请对比各帧判断"

# Most of the frame still differs after the measured pan is removed: a pan alone is not the story.
PAN_RESIDUAL_HINT = "扣除平移后大部分画面仍在变化，可能同时有镜头推拉，请对比各帧判断"


LIGHT_CHANGE_HINT = "画面整体明暗在变化（淡入淡出、闪光或光照变化），未发现大范围位移"


def _shift_direction(dx_pct: float, dy_pct: float) -> str:
    horizontal = "向左" if dx_pct <= -1.5 else "向右" if dx_pct >= 1.5 else ""
    vertical = "向上" if dy_pct <= -1.5 else "向下" if dy_pct >= 1.5 else ""
    return horizontal + vertical


def _unverified_shift_hint(dx_pct: float, dy_pct: float) -> str:
    direction = _shift_direction(dx_pct, dy_pct)
    return f"大部分画面都在变化，主要位移方向{direction}（可能是镜头平移或推拉，请对比各帧确认）"


def _change_spread(
    old_img: Image.Image,
    new_img: Image.Image,
    exclude: np.ndarray | None = None,
    ignore_light: bool = True,
) -> float:
    """Share of 16x9 cells in which at least a tenth of the pixels changed.

    `exclude` is an optional 72x128 bool mask of pixels whose change is already explained.
    With `ignore_light`, a fade or flash (one gain and offset per channel for the whole frame)
    is removed first, because it changes every pixel without moving anything.
    """
    a, b = (
        np.asarray(im.convert("RGB").resize((128, 72), Image.Resampling.BILINEAR), dtype=np.float32)
        for im in (old_img, new_img)
    )

    def spread(old: np.ndarray) -> float:
        changed = np.abs(old - b).mean(axis=2) / 255.0 > 0.05
        if exclude is not None:
            changed &= ~exclude
        return float((changed.reshape(9, 8, 16, 8).mean(axis=(1, 3)) >= 0.1).mean())

    raw = spread(a)
    if not ignore_light or raw == 0.0:
        return raw
    mean_a, mean_b = a.mean(axis=(0, 1)), b.mean(axis=(0, 1))
    da, db = a - mean_a, b - mean_b
    gain = (da * db).sum(axis=(0, 1)) / np.maximum((da * da).sum(axis=(0, 1)), 1e-3)
    return min(raw, spread(da * gain + mean_b))


def analyze_motion(
    prev_img: Image.Image,
    curr_img: Image.Image,
    config: GhostConfig | None = None,
    oldest_img: Image.Image | None = None,
) -> MotionAnalysis:
    """Compute a ~1-2ms mathematical motion summary between two consecutive frames.

    `oldest_img` (the frame before `prev_img`) widens the window used to decide whether most of
    the frame is changing: a slow zoom moves too little between two neighbouring frames.
    """
    cfg = config or GhostConfig()
    window_start = oldest_img if oldest_img is not None else prev_img
    spread = _change_spread(window_start, curr_img)
    wide = spread >= WIDE_CHANGE_SPREAD
    light_only = not wide and _change_spread(window_start, curr_img, ignore_light=False) >= WIDE_CHANGE_SPREAD
    # Use 128x72 for local diff peak so small 30-40px moving objects are preserved cleanly.
    diff_w, diff_h = 128, 72
    p_rgb = np.asarray(
        prev_img.resize((diff_w, diff_h), Image.Resampling.BILINEAR), dtype=np.float32
    )
    c_rgb = np.asarray(
        curr_img.resize((diff_w, diff_h), Image.Resampling.BILINEAR), dtype=np.float32
    )

    diff_map = np.mean(np.abs(c_rgb - p_rgb), axis=2) / 255.0
    change_intensity = float(np.mean(diff_map))
    local_peak = _local_box_peak(diff_map)
    pan_ratio = float(np.mean(diff_map > cfg.diff_threshold))

    # Quadrant activity analysis (using both mean and local peak so small moving targets show up).
    mh, mw = diff_h // 2, diff_w // 2
    quad_maps = {
        "左上": diff_map[:mh, :mw],
        "右上": diff_map[:mh, mw:],
        "左下": diff_map[mh:, :mw],
        "右下": diff_map[mh:, mw:],
    }
    quad_scores = {
        name: max(float(np.mean(qm)), _local_box_peak(qm) * 0.25) for name, qm in quad_maps.items()
    }
    static_regions = [
        name
        for name, qm in quad_maps.items()
        if float(np.mean(qm)) < cfg.static_threshold and _local_box_peak(qm) < cfg.local_static_threshold
    ]
    active_regions = [
        name
        for name, score in sorted(quad_scores.items(), key=lambda kv: kv[1], reverse=True)
        if name not in static_regions
    ][:2]

    is_truly_static = (
        change_intensity < cfg.static_threshold and local_peak < cfg.local_static_threshold
    )
    if is_truly_static and not wide:
        return MotionAnalysis(
            change_intensity=change_intensity,
            local_peak=local_peak,
            dx_pct=0.0,
            dy_pct=0.0,
            pan_ratio=pan_ratio,
            static_regions=list(quad_maps.keys()),
            active_regions=[],
            hint=f"画面基本静止，变化强度 {change_intensity:.3f}",
            change_spread=spread,
        )

    if change_intensity >= cfg.scene_cut_threshold:
        mode_note = "，已自动切换 1x3 横排三连格" if (cfg.adaptive and cfg.strip_on_scene_cut) else ""
        return MotionAnalysis(
            change_intensity=change_intensity,
            local_peak=local_peak,
            dx_pct=0.0,
            dy_pct=0.0,
            pan_ratio=pan_ratio,
            static_regions=static_regions,
            active_regions=active_regions,
            hint=f"检测到硬切镜或剧烈跳变（变化强度 {change_intensity:.2f}）{mode_note}",
            change_spread=spread,
            wide_change=wide,
        )

    # Downsample 2x to 64x36 for sub-millisecond 2D FFT phase correlation.
    p_small = p_rgb[::2, ::2]
    c_small = c_rgb[::2, ::2]
    p_gray = 0.299 * p_small[..., 0] + 0.587 * p_small[..., 1] + 0.114 * p_small[..., 2]
    c_gray = 0.299 * c_small[..., 0] + 0.587 * c_small[..., 1] + 0.114 * c_small[..., 2]
    dx, dy = _phase_correlation_shift(p_gray, c_gray)
    dx_pct = (dx / float(p_gray.shape[1])) * 100.0
    dy_pct = (dy / float(p_gray.shape[0])) * 100.0

    parts: list[str] = []
    if abs(dx_pct) >= 1.5 or abs(dy_pct) >= 1.5:
        dir_bits: list[str] = []
        cam_bits: list[str] = []
        if dx_pct <= -1.5:
            dir_bits.append("向左")
            cam_bits.append("视角右转")
        elif dx_pct >= 1.5:
            dir_bits.append("向右")
            cam_bits.append("视角左转")
        if dy_pct <= -1.5:
            dir_bits.append("向上")
            cam_bits.append("视角下低")
        elif dy_pct >= 1.5:
            dir_bits.append("向下")
            cam_bits.append("视角上抬")
        if pan_ratio >= 0.35:
            parts.append(f"整体画面{''.join(dir_bits)}移动（疑似{'/'.join(cam_bits)}）")
        elif wide:
            parts.append(_unverified_shift_hint(dx_pct, dy_pct))
        else:
            parts.append(f"主要目标{''.join(dir_bits)}移动")
    elif wide:
        parts.append(WIDE_CHANGE_HINT)
    elif light_only:
        parts.append(LIGHT_CHANGE_HINT)
    else:
        if active_regions:
            parts.append(f"局部小目标变化集中在{'/'.join(active_regions)}")
        else:
            parts.append("画面存在局部变化")

    # With a wide change "these corners are still" is only true for two neighbouring frames.
    if static_regions and len(static_regions) < 4 and not wide:
        parts.append(f"{'/'.join(static_regions)}区域静止")
    parts.append(f"变化强度 {change_intensity:.3f}（局部峰值 {local_peak:.2f}）")

    return MotionAnalysis(
        change_intensity=change_intensity,
        local_peak=local_peak,
        dx_pct=dx_pct,
        dy_pct=dy_pct,
        pan_ratio=pan_ratio,
        static_regions=static_regions,
        active_regions=active_regions,
        hint="，".join(parts),
        change_spread=spread,
        wide_change=wide,
    )


def _make_horizontal_strip(frames_chronological: Sequence[Image.Image], max_width: int | None) -> Image.Image:
    """Compose up to 3 chronological frames into a left-to-right 1x3 contact strip."""
    imgs = list(frames_chronological[-3:])
    n = len(imgs)
    divider = 2
    target_total_w = max_width if (max_width and max_width > 0) else imgs[-1].width
    tile_w = max(32, (target_total_w - divider * (n - 1)) // n)
    aspect = imgs[-1].height / float(max(1, imgs[-1].width))
    tile_h = max(32, int(round(tile_w * aspect)))

    canvas_w = tile_w * n + divider * (n - 1)
    canvas = Image.new("RGB", (canvas_w, tile_h), (24, 24, 28))
    for i, im in enumerate(imgs):
        resized = im.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        canvas.paste(resized, (i * (tile_w + divider), 0))
    return canvas


def _feather_mask(mask: np.ndarray, radius: float = 1.5) -> np.ndarray:
    """Smooth a [0, 1] float32 mask using PIL GaussianBlur for clean trail edges."""
    u8 = np.clip(mask * 255.0, 0, 255).astype(np.uint8)
    blurred = Image.fromarray(u8, mode="L").filter(ImageFilter.GaussianBlur(radius=radius))
    return np.asarray(blurred, dtype=np.float32) / 255.0


def _compose_blend_mode(aligned_newest_first: Sequence[Image.Image], cfg: GhostConfig) -> Image.Image:
    target_size = aligned_newest_first[0].size
    active_weights = np.asarray(cfg.weights[: len(aligned_newest_first)], dtype=np.float32)
    active_weights = active_weights / np.sum(active_weights)

    acc = np.zeros((target_size[1], target_size[0], 3), dtype=np.float32)
    oldest_idx = len(aligned_newest_first) - 1

    for idx, img in enumerate(aligned_newest_first):
        blur_r = cfg.blur_radii[idx]
        layer_img = img.filter(ImageFilter.GaussianBlur(radius=blur_r)) if blur_r > 0 else img
        arr = np.asarray(layer_img, dtype=np.float32)
        if cfg.enable_tint and idx == oldest_idx and len(aligned_newest_first) > 1:
            arr = _apply_tint(arr, cfg.oldest_tint_rgb, cfg.oldest_tint_offset)
        acc += arr * active_weights[idx]

    out = np.clip(np.rint(acc), 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def _desaturate_and_dim(arr: np.ndarray, sat: float, gain: float) -> np.ndarray:
    """Preserve original hue while gently reducing saturation & brightness for ghost trails."""
    luma = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2])[..., None]
    desat = luma + (arr - luma) * sat
    return np.clip(desat * gain, 0.0, 255.0)


def _compose_diff_mode(
    aligned_newest_first: Sequence[Image.Image],
    cfg: GhostConfig,
    pan_ratio: float,
) -> Image.Image:
    """Compose crisp solid newest frame + hue-faithful faded/blurred motion trails.

    Important: motion masks are ALWAYS computed from UNBLURRED frames so high-frequency
    static textures (text, grass, noise) are never falsely flagged as moving.
    """
    if len(aligned_newest_first) == 1:
        return aligned_newest_first[0].copy()

    t0_img = aligned_newest_first[0]
    t1_img = aligned_newest_first[1]
    t2_img = aligned_newest_first[2] if len(aligned_newest_first) >= 3 else None

    t0 = np.asarray(t0_img, dtype=np.float32)
    t1 = np.asarray(t1_img, dtype=np.float32)

    # Preserve original color (avoid RGB hue-warping that turns yellow objects green/orange).
    # Optional subtle cool tint only if user explicitly enables `enable_tint=True`.
    t1_ghost = _desaturate_and_dim(t1, sat=0.78, gain=0.92)
    if t2_img is not None:
        t2_raw = np.asarray(t2_img, dtype=np.float32)
        blur_r = cfg.blur_radii[2] if len(cfg.blur_radii) > 2 else 1.2
        t2_blurred = t2_img.filter(ImageFilter.GaussianBlur(radius=blur_r)) if blur_r > 0 else t2_img
        t2_ghost = _desaturate_and_dim(np.asarray(t2_blurred, dtype=np.float32), sat=0.58, gain=0.84)
        if cfg.enable_tint:
            t2_ghost = _apply_tint(t2_ghost, cfg.oldest_tint_rgb, cfg.oldest_tint_offset)
    else:
        t2_raw = None
        t2_ghost = None

    # Full-frame camera pan fallback: keep newest subject strong (72%) + hue-faithful trailing layers.
    if pan_ratio >= cfg.global_pan_ratio:
        if t2_ghost is not None:
            out = t0 * 0.72 + t1_ghost * 0.18 + t2_ghost * 0.10
        else:
            out = t0 * 0.78 + t1_ghost * 0.22
        return Image.fromarray(np.clip(np.rint(out), 0, 255).astype(np.uint8), mode="RGB")

    # Local motion mode: keep static background & newest subject 100% solid sharp!
    diff_10 = np.mean(np.abs(t1 - t0), axis=2) / 255.0
    diff_21 = np.mean(np.abs(t2_raw - t1), axis=2) / 255.0 if t2_raw is not None else None

    # The router already decided something moves. If the regular threshold selects no pixel
    # (a low-contrast subject), retry once with a gentler one so image and metadata agree.
    thresholds = [cfg.diff_threshold, max(0.04, cfg.diff_threshold * 0.5)]
    for attempt, thr in enumerate(thresholds):
        canvas = t0.copy()
        if diff_21 is not None and t2_ghost is not None:
            # Motion masks come from UNBLURRED frames so textured static backgrounds stay untouched.
            # Where object WAS at t-2 (moved away between t-2 and t-1, and not covered by t0 arrival).
            raw_old = ((diff_21 > thr) & (diff_10 <= thr * 1.15)).astype(np.float32)
            # Where object WAS at t-1 (differs from both t-2 and t0).
            raw_mid = ((diff_21 > thr) & (diff_10 > thr)).astype(np.float32)
            painted = bool(raw_old.any() or raw_mid.any())
            alpha_old = (_feather_mask(raw_old, radius=1.4) * 0.28)[..., None]
            canvas = canvas * (1.0 - alpha_old) + t2_ghost * alpha_old
            alpha_mid = (_feather_mask(raw_mid, radius=1.1) * 0.40)[..., None]
            canvas = canvas * (1.0 - alpha_mid) + t1_ghost * alpha_mid
        else:
            raw_mid = (diff_10 > thr).astype(np.float32)
            painted = bool(raw_mid.any())
            alpha_mid = (_feather_mask(raw_mid, radius=1.1) * 0.34)[..., None]
            canvas = canvas * (1.0 - alpha_mid) + t1_ghost * alpha_mid
        if painted or attempt == len(thresholds) - 1:
            break

    return Image.fromarray(np.clip(np.rint(canvas), 0, 255).astype(np.uint8), mode="RGB")


def compose_ghost_result(
    frames_chronological: Sequence[Image.Image],
    config: GhostConfig | None = None,
) -> GhostFrameResult:
    """Compose a motion-ghosted image with adaptive mode selection and motion_hint."""
    if not frames_chronological:
        raise ValueError("frames_chronological must contain at least one image.")

    cfg = config or GhostConfig()
    recent = list(frames_chronological[-cfg.window_size :])
    prepared_chrono = [_prepare_frame(f, cfg.max_width) for f in recent]
    target_size = prepared_chrono[-1].size
    aligned_chrono = [
        img if img.size == target_size else img.resize(target_size, Image.Resampling.LANCZOS)
        for img in prepared_chrono
    ]

    if len(aligned_chrono) == 1:
        motion = MotionAnalysis(
            change_intensity=0.0,
            local_peak=0.0,
            dx_pct=0.0,
            dy_pct=0.0,
            pan_ratio=0.0,
            static_regions=["左上", "右上", "左下", "右下"],
            active_regions=[],
            hint="单帧输入，无时序变化",
        )
        return GhostFrameResult(
            image=aligned_chrono[0].copy(),
            mode_used="single",
            scene_cut=False,
            motion=motion,
        )

    oldest = aligned_chrono[-3] if len(aligned_chrono) >= 3 else None
    motion = analyze_motion(aligned_chrono[-2], aligned_chrono[-1], config=cfg, oldest_img=oldest)
    scene_cut = motion.change_intensity >= cfg.scene_cut_threshold

    # A cut between the two OLDER frames would smear the previous scene over the new one.
    if len(aligned_chrono) >= 3 and not scene_cut:
        older_motion = analyze_motion(aligned_chrono[-3], aligned_chrono[-2], config=cfg)
        older = older_motion.change_intensity
        # Either a clear cut, or a jump that changed most of the frame followed by a nearly
        # unchanged pair (the new scene settled right after it): in both cases the oldest
        # frame belongs to another shot. One object that merely slows down changes only a
        # small part of the frame and keeps its history.
        settled = (
            older >= 0.5 * cfg.scene_cut_threshold
            and older_motion.pan_ratio >= 0.5
            and older >= 4.0 * max(motion.change_intensity, 0.005)
        )
        if older >= cfg.scene_cut_threshold or settled:
            aligned_chrono = aligned_chrono[-2:]
            motion = analyze_motion(aligned_chrono[-2], aligned_chrono[-1], config=cfg)

    if cfg.adaptive:
        if (
            motion.change_intensity < cfg.static_threshold
            and motion.local_peak < cfg.local_static_threshold
            and not motion.wide_change
        ):
            return GhostFrameResult(
                image=aligned_chrono[-1].copy(),
                mode_used="static",
                scene_cut=False,
                motion=motion,
            )
        if scene_cut:
            if cfg.strip_on_scene_cut:
                strip = _make_horizontal_strip(aligned_chrono, cfg.max_width)
                return GhostFrameResult(
                    image=strip,
                    mode_used="strip_1x3",
                    scene_cut=True,
                    motion=motion,
                )
            return GhostFrameResult(
                image=aligned_chrono[-1].copy(),
                mode_used="scene_cut_single",
                scene_cut=True,
                motion=motion,
            )

    direction_known = "整体画面" in motion.hint
    if cfg.object_hint and len(aligned_chrono) >= 3 and not scene_cut:
        from .flow import camera_steady  # local imports: both build on this module
        from .trajectory import track_objects

        tracking = track_objects(aligned_chrono)
        strength = f"变化强度 {motion.change_intensity:.3f}（局部峰值 {motion.local_peak:.2f}）"
        if motion.wide_change and tracking.camera and not direction_known:
            # The measured pan replaces "cannot tell what this is".
            motion.hint = f"{PAN_RESIDUAL_HINT}，{strength}" if tracking.skipped_reason else strength
        elif motion.wide_change and direction_known and not tracking.camera:
            # The global shift does not line the frames up, so it is not a plain pan
            # (a zoom whose focus is off-centre looks like one).
            direction_known = False
            motion.hint = f"{_unverified_shift_hint(motion.dx_pct, motion.dy_pct)}，{strength}"
        if motion.wide_change and WIDE_CHANGE_HINT in motion.hint and camera_steady(aligned_chrono):
            motion.hint = motion.hint.replace(WIDE_CHANGE_HINT, STEADY_CAMERA_HINT)
        if tracking.tracks:
            motion.objects = [t.to_dict() for t in tracking.tracks]
            if motion.wide_change and not tracking.camera and not direction_known:
                # Tracks that explain the change (one large subject) keep the ghost image.
                rest = _change_spread(aligned_chrono[0], aligned_chrono[-1], tracking.explained_mask())
                if rest < WIDE_CHANGE_SPREAD:
                    motion.wide_change = False
                    motion.hint = strength
            motion.hint = f"{tracking.hint}；{motion.hint}"
        elif tracking.camera and "整体画面" not in motion.hint:
            # A pan across mostly flat scenery moves too few pixels for the global analysis
            # to call it a pan; the tracker's camera estimate does, so say it up front.
            motion.hint = f"镜头：{tracking.camera['hint']}；{motion.hint}"
        if tracking.camera:
            direction_known = direction_known or not tracking.skipped_reason

    if cfg.adaptive and cfg.tile_on_wide_change and motion.wide_change and not scene_cut and not direction_known:
        # Ghosts of a zoom are faint double edges everywhere; plain frames side by side are readable.
        motion.hint += "；已改用横排拼图，从左到右为从旧到新"
        return GhostFrameResult(
            image=_make_horizontal_strip(aligned_chrono, cfg.max_width),
            mode_used="strip_1x3",
            scene_cut=False,
            motion=motion,
        )

    newest_first = list(reversed(aligned_chrono))
    if cfg.mode == "diff":
        img = _compose_diff_mode(newest_first, cfg, pan_ratio=motion.pan_ratio)
        return GhostFrameResult(
            image=img,
            mode_used="ghost_diff",
            scene_cut=scene_cut,
            motion=motion,
        )

    img = _compose_blend_mode(newest_first, cfg)
    return GhostFrameResult(
        image=img,
        mode_used="ghost_blend",
        scene_cut=scene_cut,
        motion=motion,
    )


def compose_ghost_frame(
    frames_chronological: Sequence[Image.Image],
    config: GhostConfig | None = None,
) -> Image.Image:
    """Compose a single motion-ghosted image from frames ordered oldest -> newest."""
    return compose_ghost_result(frames_chronological, config=config).image


@dataclass
class GhostCompositor:
    """Stateful streaming compositor with adaptive routing and scene-cut handling."""

    config: GhostConfig = field(default_factory=GhostConfig)
    _buffer: deque[Image.Image] = field(default_factory=deque, init=False, repr=False)
    _last_arr: np.ndarray | None = field(default=None, init=False, repr=False)

    def reset(self) -> None:
        """Clear accumulated history frames."""
        self._buffer.clear()
        self._last_arr = None

    def push_with_meta(self, frame: Image.Image) -> GhostFrameResult:
        """Push a new chronological frame and return full GhostFrameResult."""
        prepared = _prepare_frame(frame, self.config.max_width)
        curr_arr = np.asarray(prepared, dtype=np.float32)

        scene_cut = False
        if self._last_arr is not None:
            diff = _frame_diff(self._last_arr, curr_arr)
            if diff >= self.config.scene_cut_threshold:
                scene_cut = True

        # Keep previous frames when emitting a 1x3 strip on scene cut, then reset for subsequent frames.
        self._buffer.append(prepared)
        while len(self._buffer) > self.config.window_size:
            self._buffer.popleft()

        no_resize_cfg = replace(self.config, max_width=None)

        if scene_cut and not (self.config.adaptive and self.config.strip_on_scene_cut):
            # Non-strip mode: drop stale history immediately before composing.
            self._buffer.clear()
            self._buffer.append(prepared)

        result = compose_ghost_result(list(self._buffer), config=no_resize_cfg)
        result.scene_cut = scene_cut or result.scene_cut

        if scene_cut:
            # Reset history after emitting the cut frame so next frame starts clean on the new scene.
            self._buffer.clear()
            self._buffer.append(prepared)

        self._last_arr = curr_arr
        return result

    def push(self, frame: Image.Image) -> tuple[Image.Image, bool]:
        """Push a new chronological frame and return (ghosted_image, scene_cut_detected)."""
        res = self.push_with_meta(frame)
        return res.image, res.scene_cut
