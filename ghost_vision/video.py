"""Video frame extraction and temporal motion-ghosting pipeline (via FFmpeg).

v0.2.0 adds fast timestamp seeking (`-ss` before `-i`) for long videos so
extracting e.g. 12 ghost frames from a 10-minute recording only decodes ~36
frames instead of dumping thousands of PNGs to disk.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from .core import GhostCompositor, GhostConfig, GhostFrameResult, compose_ghost_result

_FPS_RE = re.compile(r"Video:.*?(\d+(?:\.\d+)?) fps")
_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")


@dataclass
class VideoGhostResult:
    """Result summary for video ghost-frame extraction."""

    video_path: str
    output_dir: str
    fps: float
    raw_frame_count: int
    fast_seek_used: bool = False
    output_paths: list[str] = field(default_factory=list)
    scene_cut_indices: list[int] = field(default_factory=list)
    frames_meta: list[dict] = field(default_factory=list)


def _resolve_ffmpeg(ffmpeg_path: str | None = None) -> str:
    candidate = ffmpeg_path or shutil.which("ffmpeg")
    if not candidate:
        raise RuntimeError(
            "FFmpeg executable not found in PATH. Please install FFmpeg or pass --ffmpeg-path."
        )
    return candidate


def _probe_duration_sec(video_path: Path, ffmpeg_bin: str) -> float | None:
    """Return video duration in seconds via ffprobe or ffmpeg stderr fallback."""
    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(video_path),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            try:
                val = float(proc.stdout.strip())
                if val > 0:
                    return val
            except ValueError:
                pass

    # Fallback: parse `Duration: HH:MM:SS.xx` from `ffmpeg -i`.
    proc = subprocess.run(
        [ffmpeg_bin, "-hide_banner", "-i", str(video_path)],
        capture_output=True,
        text=True,
    )
    match = _DURATION_RE.search(proc.stderr or "")
    if match:
        h, m, s = int(match.group(1)), int(match.group(2)), float(match.group(3))
        total = h * 3600.0 + m * 60.0 + s
        return total if total > 0 else None
    return None


def _probe_fps(video_path: Path, ffmpeg_bin: str) -> float | None:
    """Return the frame rate FFmpeg reports for the first video stream."""
    proc = subprocess.run(
        [ffmpeg_bin, "-hide_banner", "-i", str(video_path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    match = _FPS_RE.search(proc.stderr or "")
    return float(match.group(1)) if match and float(match.group(1)) > 0 else None


def _save_image(img: Image.Image, path: Path, config: GhostConfig) -> None:
    fmt = config.output_format.upper()
    if fmt in {"JPG", "JPEG"}:
        img.save(path, format="JPEG", quality=config.jpeg_quality, optimize=True)
    else:
        img.save(path, format=fmt)


def _extract_fast_seek(
    src: Path,
    out_dir: Path,
    start_sec: float,
    end_sec: float,
    fps: float,
    max_frames: int,
    cfg: GhostConfig,
    ffmpeg_bin: str,
    ext: str,
) -> VideoGhostResult:
    """Seek directly to `max_frames` timestamps inside [start_sec, end_sec]."""
    window_span = (cfg.window_size - 1) / fps
    usable_end = max(start_sec, end_sec - (window_span + 0.05))
    span = max(0.0, usable_end - start_sec)
    if max_frames == 1:
        timestamps = [start_sec + span * 0.5]
    else:
        timestamps = [start_sec + span * (i / float(max_frames - 1)) for i in range(max_frames)]

    vf_filters = [f"fps={fps}"]
    if cfg.max_width and cfg.max_width > 0:
        vf_filters.append(f"scale='min({cfg.max_width},iw)':-2")
    vf_arg = ",".join(vf_filters)

    output_paths: list[str] = []
    scene_cuts: list[int] = []
    frames_meta: list[dict] = []
    raw_count = 0

    with tempfile.TemporaryDirectory(prefix="ghost_vision_seek_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        for idx, t_start in enumerate(timestamps, start=1):
            burst_dir = tmp_path / f"b_{idx:04d}"
            burst_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{t_start:.3f}",
                "-i",
                str(src),
                "-vf",
                vf_arg,
                "-frames:v",
                str(cfg.window_size),
                str(burst_dir / "f_%02d.png"),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                continue

            burst_files = sorted(burst_dir.glob("f_*.png"))
            if not burst_files:
                continue
            raw_count += len(burst_files)

            imgs = []
            try:
                for bf in burst_files:
                    imgs.append(Image.open(bf).convert("RGB"))
                res: GhostFrameResult = compose_ghost_result(imgs, config=cfg)
            finally:
                for im in imgs:
                    im.close()

            ts_ms = int(round((t_start + window_span) * 1000))
            out_file = out_dir / f"ghost_{idx:04d}_{ts_ms:07d}ms.{ext}"
            _save_image(res.image, out_file, cfg)
            output_paths.append(str(out_file))
            if res.scene_cut:
                scene_cuts.append(idx - 1)
            frames_meta.append(
                {
                    "path": str(out_file),
                    "timestamp_ms": ts_ms,
                    "mode_used": res.mode_used,
                    "scene_cut": res.scene_cut,
                    "motion_hint": res.motion.hint,
                }
            )

    if not output_paths:
        raise RuntimeError(f"Fast-seek FFmpeg extracted 0 frames from {src}")

    return VideoGhostResult(
        video_path=str(src),
        output_dir=str(out_dir),
        fps=fps,
        raw_frame_count=raw_count,
        fast_seek_used=True,
        output_paths=output_paths,
        scene_cut_indices=scene_cuts,
        frames_meta=frames_meta,
    )


def extract_ghost_frames_from_video(
    video_path: str | Path,
    output_dir: str | Path,
    fps: float = 8.0,
    stride: int = 1,
    max_frames: int | None = None,
    seek_mode: str = "auto",
    start_sec: float | None = None,
    end_sec: float | None = None,
    config: GhostConfig | None = None,
    ffmpeg_path: str | None = None,
) -> VideoGhostResult:
    """Extract frames from a video and render temporal motion-ghosted images.

    Args:
        video_path: Input video file path.
        output_dir: Directory where composed ghost images will be saved.
        fps: Frame extraction rate passed to FFmpeg (default 8.0 fps = 0.125s/frame).
        stride: Save 1 ghost image every `stride` extracted frames (default 1).
        max_frames: Optional cap on saved ghost images (customizable; None/0 = unlimited).
        seek_mode: 'auto' (fast-seek when clip is much longer than max_frames),
            'fast' (always seek to `max_frames` timestamps), or 'full' (always decode continuously).
        start_sec: Optional clip start timestamp in seconds.
        end_sec: Optional clip end timestamp in seconds.
        config: Optional GhostConfig.
        ffmpeg_path: Optional explicit path to ffmpeg binary.
    """
    src = Path(video_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Video file not found: {src}")

    if fps <= 0:
        raise ValueError("fps must be positive.")
    if stride < 1:
        raise ValueError("stride must be >= 1.")
    if seek_mode not in ("auto", "fast", "full"):
        raise ValueError(f"seek_mode must be 'auto', 'fast', or 'full', got {seek_mode!r}")

    cfg = config or GhostConfig()
    ffmpeg_bin = _resolve_ffmpeg(ffmpeg_path)
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ext = "jpg" if cfg.output_format.upper() in {"JPG", "JPEG"} else cfg.output_format.lower()

    clip_start = max(0.0, float(start_sec)) if start_sec is not None else 0.0
    duration_sec = _probe_duration_sec(src, ffmpeg_bin)
    clip_end = (
        min(float(end_sec), duration_sec)
        if (end_sec is not None and duration_sec is not None)
        else (float(end_sec) if end_sec is not None else duration_sec)
    )
    if clip_end is not None and clip_end <= clip_start:
        raise ValueError(f"end_sec ({clip_end}) must be greater than start_sec ({clip_start}).")

    # Fast-seek path: user-controlled via seek_mode & max_frames (total decoded ≈ max_frames * window_size).
    if seek_mode != "full" and max_frames and max_frames > 0 and clip_end is not None:
        clip_len = clip_end - clip_start
        should_fast_seek = (seek_mode == "fast") or (
            (clip_len * fps) > (max_frames * cfg.window_size * 1.5)
        )
        if should_fast_seek:
            return _extract_fast_seek(
                src=src,
                out_dir=out_dir,
                start_sec=clip_start,
                end_sec=clip_end,
                fps=fps,
                max_frames=max_frames,
                cfg=cfg,
                ffmpeg_bin=ffmpeg_bin,
                ext=ext,
            )

    with tempfile.TemporaryDirectory(prefix="ghost_vision_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        vf_filters = [f"fps={fps}"]
        if cfg.max_width and cfg.max_width > 0:
            vf_filters.append(f"scale='min({cfg.max_width},iw)':-2")

        cmd = [ffmpeg_bin, "-hide_banner", "-loglevel", "error"]
        if clip_start > 0:
            cmd.extend(["-ss", f"{clip_start:.3f}"])
        cmd.extend(["-i", str(src)])
        if clip_end is not None:
            cmd.extend(["-t", f"{max(0.05, clip_end - clip_start):.3f}"])
        cmd.extend(["-vf", ",".join(vf_filters), str(tmp_path / "raw_%06d.png")])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg failed (code {proc.returncode}): {proc.stderr.strip()}")

        raw_files = sorted(tmp_path.glob("raw_*.png"))
        if not raw_files:
            raise RuntimeError(f"FFmpeg extracted 0 frames from {src}")

        compositor = GhostCompositor(config=cfg)
        candidates: list[tuple[int, GhostFrameResult]] = []
        scene_cuts: list[int] = []

        for idx, frame_file in enumerate(raw_files):
            with Image.open(frame_file) as im:
                res = compositor.push_with_meta(im)
            if res.scene_cut:
                scene_cuts.append(idx)
            if idx % stride == 0 and (
                idx >= cfg.window_size - 1 or res.scene_cut or len(raw_files) < cfg.window_size
            ):
                candidates.append((idx, res))

        if not candidates:
            with Image.open(raw_files[-1]) as im:
                res = compositor.push_with_meta(im)
            candidates.append((len(raw_files) - 1, res))

        if max_frames and max_frames > 0 and len(candidates) > max_frames:
            if max_frames == 1:
                selected = [candidates[-1]]
            else:
                step = (len(candidates) - 1) / float(max_frames - 1)
                selected = [candidates[int(round(i * step))] for i in range(max_frames)]
        else:
            selected = candidates

        output_paths: list[str] = []
        frames_meta: list[dict] = []
        for out_idx, (raw_idx, res) in enumerate(selected, start=1):
            ts_ms = int(round((clip_start + (raw_idx / fps)) * 1000))
            out_file = out_dir / f"ghost_{out_idx:04d}_{ts_ms:07d}ms.{ext}"
            _save_image(res.image, out_file, cfg)
            output_paths.append(str(out_file))
            frames_meta.append(
                {
                    "path": str(out_file),
                    "timestamp_ms": ts_ms,
                    "mode_used": res.mode_used,
                    "scene_cut": res.scene_cut,
                    "motion_hint": res.motion.hint,
                }
            )

    return VideoGhostResult(
        video_path=str(src),
        output_dir=str(out_dir),
        fps=fps,
        raw_frame_count=len(raw_files),
        fast_seek_used=False,
        output_paths=output_paths,
        scene_cut_indices=scene_cuts,
        frames_meta=frames_meta,
    )
