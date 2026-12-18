"""One overview image per shot: a small grid of ghost frames for reviewing long videos.

Reviewing a 23-shot episode frame by frame costs 150+ images. `shot_sheets` splits the video
at its cuts (found automatically or given) and packs every shot into a single grid, e.g. 2 rows
x 3 columns. Each tile is the ghost image of the busiest moment in its time slice, labelled
with shot number, tile number and time, so the sheet shows poses *and* movement.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from .continuity import _SCAN_FPS, _detect, _given_cuts, _scan_video, extract_burst
from .core import GhostConfig, compose_ghost_result
from .trajectory import contact_sheet
from .video import _probe_duration_sec, _resolve_ffmpeg, _save_image

# Frames this close to a cut may still be blended with the neighbouring shot. A given time may
# mark the start of a dissolve, hence the larger margin after a cut.
_AFTER_CUT_SEC = 0.20
_BEFORE_CUT_SEC = 0.12

SHEET_PROMPT_ZH = (
    "每张图是一个镜头的汇总：先左后右、先上后下为时间顺序，每格上方标注「镜头号-格号 时间」。"
    "每格取该时间段里动作最大的一刻，清晰实色是当时的画面，半透明残影是约 0.25 秒内更早的位置，不是多个物体。"
)
SHEET_PROMPT_EN = (
    "Each image sums up one shot: tiles run left to right, then top to bottom in time order, labelled "
    "'shot-tile time' above each tile. Every tile shows the busiest moment of its time slice: solid content "
    "is that moment, translucent ghosts are positions up to about 0.25 s earlier, not extra objects."
)


@dataclass
class ShotSheets:
    """Summary of the sheets written for one video."""

    video_path: str
    output_dir: str
    rows: int
    cols: int
    shots: list[dict] = field(default_factory=list)
    output_paths: list[str] = field(default_factory=list)
    # Given cut times that were dropped because they mark the start or end of the video.
    ignored_cut_times: list[float] = field(default_factory=list)

    def summary(self) -> dict:
        """Short form: one line of text per shot, with only the hints that name a movement."""
        shots = []
        for shot in self.shots:
            item = {k: v for k, v in shot.items() if k != "tiles"}
            moves = [
                f"{k}格 {tile['time_sec']:.1f}s：{tile['hint'].split('；局部')[0]}"
                for k, tile in enumerate(shot.get("tiles", []), start=1)
                if tile["hint"].startswith(("目标", "镜头"))
            ]
            if moves:
                item["motion"] = moves
            shots.append(item)
        data = self.to_dict()
        data["shots"] = shots
        del data["output_paths"]  # every shot carries its own path
        return data

    def to_dict(self) -> dict:
        return {
            "video_path": self.video_path,
            "output_dir": self.output_dir,
            "grid": f"{self.rows}x{self.cols}",
            "shot_count": len(self.shots),
            "shots": self.shots,
            "output_paths": self.output_paths,
            "ignored_cut_times": self.ignored_cut_times,
        }


def _pick_moments(step: np.ndarray, start: float, end: float, count: int, span: float) -> list[float]:
    """Start times of `count` windows of length `span`: the busiest one in each equal time slice."""
    room = end - start - span
    # Windows must not show the same moment twice in a very short shot.
    count = max(1, min(count, int(room / span) + 1))
    slice_len = (end - start) / count
    width = max(1, int(round(span * _SCAN_FPS)))
    out: list[float] = []
    for k in range(count):
        lo = start + k * slice_len
        hi = max(lo, lo + slice_len - span)
        middle = (lo + hi) / 2.0
        options = np.arange(int(np.ceil(lo * _SCAN_FPS)), int(np.floor(hi * _SCAN_FPS)) + 1)
        motion = np.asarray([step[i : i + width].sum() for i in options], dtype=np.float64)
        if not len(options) or motion.max() - motion.min() < 0.004 * width:
            out.append(middle)  # nothing stands out: keep the tiles evenly spaced
        else:
            out.append(float(options[int(np.argmax(motion))]) / _SCAN_FPS)
    return out


def shot_sheets(
    video_path: str | Path,
    output_dir: str | Path,
    cut_times: Sequence[float] | None = None,
    rows: int = 2,
    cols: int = 3,
    fps: float = 8.0,
    scene_threshold: float = 0.3,
    sheet_size: int = 1600,
    config: GhostConfig | None = None,
    ffmpeg_path: str | None = None,
) -> ShotSheets:
    """Write one `rows` x `cols` ghost overview per shot of a video.

    Shots are split at `cut_times` (seconds) or, without them, at the detected cuts; a video
    without cuts gives one sheet. `sheet_size` limits the longest side of a sheet.
    """
    if not (1 <= rows <= 6 and 1 <= cols <= 6):
        raise ValueError("rows and cols must be between 1 and 6.")
    if fps <= 0:
        raise ValueError("fps must be positive.")
    if not 320 <= sheet_size <= 8192:
        raise ValueError("sheet_size must be between 320 and 8192.")
    src = Path(video_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Video file not found: {src}")
    ffmpeg_bin = _resolve_ffmpeg(ffmpeg_path)
    scan = _scan_video(src, ffmpeg_bin)
    duration = _probe_duration_sec(src, ffmpeg_bin) or (len(scan.step) + 1) / _SCAN_FPS
    if cut_times is not None:
        cuts = _given_cuts(cut_times, duration)
    else:
        if not 0.0 < scene_threshold < 1.0:
            raise ValueError("scene_threshold must be between 0 and 1.")
        cuts = _detect(src, scene_threshold, ffmpeg_bin, scan)

    # Tiles are small: tiling or stripping inside one would be unreadable.
    cfg = replace(
        config or GhostConfig(),
        max_width=max(160, sheet_size // cols),
        strip_on_scene_cut=False,
        tile_on_wide_change=False,
    )
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = "jpg" if cfg.output_format.upper() in {"JPG", "JPEG"} else cfg.output_format.lower()
    report = ShotSheets(video_path=str(src), output_dir=str(out_dir), rows=rows, cols=cols)
    report.ignored_cut_times = sorted({round(float(t), 3) for t in cut_times or ()} - set(cuts))
    span = (cfg.window_size - 1) / fps

    def tile(at: float) -> tuple[Image.Image, dict] | None:
        frames = extract_burst(src, at, cfg.window_size, fps, cfg.max_width, ffmpeg_path)
        if not frames:
            return None
        res = compose_ghost_result(frames, config=cfg)
        return res.image, {"time_sec": round(at + span, 2), "mode_used": res.mode_used, "hint": res.motion.hint}

    def single(at: float) -> tuple[Image.Image, dict] | None:
        # A shot shorter than one ghost window: a plain frame, nothing borrowed from its neighbours.
        frames = extract_burst(src, at, 1, 60.0, cfg.max_width, ffmpeg_path)
        hint = "镜头太短，只取中间一帧，没有运动信息"
        return (frames[0], {"time_sec": round(at, 2), "mode_used": "single", "hint": hint}) if frames else None

    edges = [0.0, *cuts, duration]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for number, (start, end) in enumerate(zip(edges, edges[1:]), start=1):
            first = start + (_AFTER_CUT_SEC if number > 1 else 0.0)
            last = end - (_BEFORE_CUT_SEC if number < len(edges) - 1 else 0.08)
            shot: dict = {"shot": number, "start_sec": round(start, 3), "end_sec": round(end, 3)}
            report.shots.append(shot)
            if last - first > span:
                done = [t for t in pool.map(tile, _pick_moments(scan.step, first, last, rows * cols, span)) if t]
            else:
                done = [t for t in [single((start + end) / 2.0)] if t]
            if not done:
                shot.update({"skipped": True, "reason": "镜头太短，取不到画面"})
                continue
            labels = [f"{number}-{k}  {meta['time_sec']:.1f}s" for k, (_, meta) in enumerate(done, start=1)]
            out_file = out_dir / f"shot_{number:03d}_{int(round(start * 1000)):07d}ms.{ext}"
            _save_image(contact_sheet([im for im, _ in done], labels, cols, sheet_size), out_file, cfg)
            shot.update({"path": str(out_file), "tiles": [meta for _, meta in done]})
            report.output_paths.append(str(out_file))
    return report
