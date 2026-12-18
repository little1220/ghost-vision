"""Video helpers for trajectory frames and cut-continuity reports (via FFmpeg).

- `trajectory_from_video`: one trajectory image for the burst that starts at a timestamp.
- `detect_cuts`: timestamps of hard cuts (FFmpeg's scene score) and short dissolves.
- `continuity_report`: for every cut, found or given, a side-by-side A|B trajectory image plus a verdict on
  whether motion direction and speed carry across the cut.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from .core import GhostConfig
from .trajectory import (
    CutContinuityResult,
    TrackConfig,
    TrajectoryResult,
    compare_cut,
    compose_trajectory,
    contact_sheet,
)
from .video import _probe_duration_sec, _probe_fps, _resolve_ffmpeg, _save_image

_PTS_RE = re.compile(r"pts_time:\s*([0-9.]+)")


@dataclass
class ContinuityReport:
    """Summary of every analysed cut in a video."""

    video_path: str
    output_dir: str
    fps: float
    frames_per_side: int
    cut_count: int
    cuts: list[dict] = field(default_factory=list)
    output_paths: list[str] = field(default_factory=list)
    # Overview images, each with several A|B pairs (only when asked for).
    sheet_paths: list[str] = field(default_factory=list)
    # Given cut times that were dropped because they mark the start or end of the video.
    ignored_cut_times: list[float] = field(default_factory=list)

    def summary(self) -> dict:
        """Verdict and hint per cut without the tracking details."""
        keys = ("index", "cut_sec", "cut_found", "transition_sec", "verdict", "hint", "skipped", "reason", "path")
        data = self.to_dict()
        data["cuts"] = [{k: cut[k] for k in keys if k in cut} for cut in self.cuts]
        return data

    def to_dict(self) -> dict:
        return {
            "video_path": self.video_path,
            "output_dir": self.output_dir,
            "fps": self.fps,
            "frames_per_side": self.frames_per_side,
            "cut_count": self.cut_count,
            "analysed": len(self.cuts),
            "cuts": self.cuts,
            "output_paths": self.output_paths,
            "sheet_paths": self.sheet_paths,
            "ignored_cut_times": self.ignored_cut_times,
        }


def extract_burst(
    video_path: str | Path,
    start_sec: float,
    frame_count: int,
    fps: float = 12.0,
    max_width: int | None = 960,
    ffmpeg_path: str | None = None,
) -> list[Image.Image]:
    """Decode `frame_count` consecutive frames at `fps` starting from `start_sec`."""
    src = Path(video_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Video file not found: {src}")
    if fps <= 0 or frame_count < 1:
        raise ValueError("fps must be positive and frame_count >= 1.")
    ffmpeg_bin = _resolve_ffmpeg(ffmpeg_path)
    filters = [f"fps={fps}"]
    if max_width and max_width > 0:
        filters.append(f"scale='min({max_width},iw)':-2")

    with tempfile.TemporaryDirectory(prefix="ghost_vision_burst_") as tmp_dir:
        cmd = [
            ffmpeg_bin, "-hide_banner", "-loglevel", "error",
            "-ss", f"{max(0.0, start_sec):.3f}", "-i", str(src),
            "-vf", ",".join(filters), "-frames:v", str(frame_count),
            str(Path(tmp_dir) / "f_%03d.png"),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg failed (code {proc.returncode}): {proc.stderr.strip()}")
        frames: list[Image.Image] = []
        for path in sorted(Path(tmp_dir).glob("f_*.png")):
            with Image.open(path) as im:
                frames.append(im.convert("RGB"))
    return frames


def trajectory_from_video(
    video_path: str | Path,
    output_path: str | Path,
    at_sec: float = 0.0,
    frame_count: int = 6,
    fps: float = 12.0,
    config: GhostConfig | None = None,
    track_config: TrackConfig | None = None,
    ffmpeg_path: str | None = None,
    annotate: bool = True,
) -> TrajectoryResult:
    """Write one trajectory image for the burst of `frame_count` frames starting at `at_sec`."""
    if frame_count < 3:
        raise ValueError("frame_count must be >= 3 (direction needs at least 3 frames).")
    cfg = config or GhostConfig()
    frames = extract_burst(video_path, at_sec, frame_count, fps, cfg.max_width, ffmpeg_path)
    if len(frames) < 3:
        raise ValueError(
            f"Only {len(frames)} frame(s) available at {at_sec}s (need at least 3); "
            "the timestamp is at or beyond the end of the video."
        )
    result = compose_trajectory(frames, cfg, track_config, annotate=annotate)
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    _save_image(result.image, out, cfg)
    return result


_SCAN_FPS = 12
_SCAN_SIZE = (48, 27)
# A dissolve of up to ~0.2 s fits between two frames this many scan steps apart.
_SCAN_GAP = 3
# Calibrated on 4 finished animation episodes (66 joins, mostly 0.04-0.14 s dissolves): joins
# measure 0.11-0.55 with a contrast of 2.9 and up; nothing inside a shot exceeds 0.06 / 2.6.
_SOFT_CUT_DIFF = 0.08
_SOFT_CUT_CONTRAST = 2.8


@dataclass
class _Scan:
    """Low-resolution change profile of a whole video, sampled at `_SCAN_FPS`."""

    # Difference between frame i and i+1.
    step: np.ndarray
    # Difference between frame i and i+_SCAN_GAP.
    gap: np.ndarray
    # True where frame i+_SCAN_GAP shows a different picture, not the same one re-lit or one
    # with something new in front of it.
    new_picture: np.ndarray


def _is_new_picture(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per pair of frames (n, h, w, 3): is `b` another picture than `a`?"""
    changed = (np.abs(a - b).mean(axis=3) > 0.04).mean(axis=(1, 2)) >= 0.55
    x = a - a.mean(axis=(1, 2), keepdims=True)
    y = b - b.mean(axis=(1, 2), keepdims=True)
    # Best brightness/contrast change per colour channel that turns one picture into the other.
    gain = (x * y).sum(axis=(1, 2), keepdims=True) / np.maximum((x * x).sum(axis=(1, 2), keepdims=True), 1e-6)
    left = np.abs(y - gain * x).mean(axis=(1, 2, 3))
    detail_a, detail_b = np.abs(x).mean(axis=(1, 2, 3)), np.abs(y).mean(axis=(1, 2, 3))
    relit = (detail_a > 0.012) & (detail_b > 0.012) & (left < 0.35 * detail_b)
    return changed & ~relit


def _scan_video(src: Path, ffmpeg_bin: str) -> _Scan:
    """Measure frame-to-frame change over the whole video without keeping the frames."""
    w, h = _SCAN_SIZE
    frame_bytes = w * h * 3
    cmd = [
        ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-i", str(src), "-an",
        "-vf", f"fps={_SCAN_FPS},scale={w}:{h}:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    step: list[np.ndarray] = []
    gap: list[np.ndarray] = []
    new_picture: list[np.ndarray] = []
    tail = np.zeros((0, h, w, 3), dtype=np.float32)
    # stderr goes to a file: a full pipe would block FFmpeg while stdout is being read.
    with tempfile.TemporaryFile() as log, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log) as proc:
        assert proc.stdout is not None
        while True:
            data = proc.stdout.read(frame_bytes * 256)
            count = len(data) // frame_bytes
            if not count:
                break
            block = np.frombuffer(data[: count * frame_bytes], dtype=np.uint8).reshape(count, h, w, 3)
            x = np.concatenate([tail, block.astype(np.float32) / 255.0])
            # `tail` holds exactly the frames whose differences still lack a partner.
            if len(x) > _SCAN_GAP:
                n = len(x) - _SCAN_GAP
                step.append(np.abs(x[1 : n + 1] - x[:n]).mean(axis=(1, 2, 3)))
                gap.append(np.abs(x[_SCAN_GAP:] - x[:n]).mean(axis=(1, 2, 3)))
                new_picture.append(_is_new_picture(x[:n], x[_SCAN_GAP:]))
                tail = x[n:]
            else:
                tail = x
        code = proc.wait()
        if code != 0:
            log.seek(0)
            raise RuntimeError(f"FFmpeg failed (code {code}): {log.read().decode('utf-8', 'replace').strip()[-400:]}")
    rest = np.abs(np.diff(tail, axis=0)).mean(axis=(1, 2, 3)) if len(tail) > 1 else np.zeros(0)
    empty = np.zeros(0)
    return _Scan(
        step=np.concatenate([*step, rest, empty]),
        gap=np.concatenate([*gap, empty]),
        new_picture=np.concatenate([*new_picture, np.zeros(0, dtype=bool)]),
    )


def _soft_cuts(scan: _Scan) -> list[float]:
    """Joins between shots seen as a large change between two calm stretches.

    Comparing frames 0.25 s apart makes a short dissolve as visible as a hard cut, while
    motion inside a shot changes the picture about as much before and after as across.
    """
    g, d = _SCAN_GAP, scan.gap
    n = len(d)
    if n == 0:
        return []
    before = np.concatenate([np.full(min(g, n), 0.0), d[: max(0, n - g)]])
    after = np.concatenate([d[g:], np.full(min(g, n), 0.0)])
    contrast = d / (np.maximum(before, after) + 0.01)
    hits = np.nonzero((d >= _SOFT_CUT_DIFF) & (contrast >= _SOFT_CUT_CONTRAST) & scan.new_picture)[0]
    times: list[float] = []
    run: list[int] = []
    for i in [*hits.tolist(), None]:
        if run and (i is None or i - run[-1] > g):
            best = max(run, key=lambda j: contrast[j])
            times.append(round((best + g / 2.0) / _SCAN_FPS, 3))
            run = []
        if i is not None:
            run.append(i)
    return times


def detect_cuts(
    video_path: str | Path,
    scene_threshold: float = 0.3,
    ffmpeg_path: str | None = None,
    soft_cuts: bool = True,
) -> list[float]:
    """Return timestamps (seconds) of cuts.

    Hard cuts come from FFmpeg's scene-change score. With `soft_cuts`, joins smoothed by a
    short dissolve (up to about 0.25 s) are found as well; longer fades are not.
    """
    src = Path(video_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Video file not found: {src}")
    if not 0.0 < scene_threshold < 1.0:
        raise ValueError("scene_threshold must be between 0 and 1.")
    ffmpeg_bin = _resolve_ffmpeg(ffmpeg_path)
    return _detect(src, scene_threshold, ffmpeg_bin, _scan_video(src, ffmpeg_bin) if soft_cuts else None)


def _detect(src: Path, scene_threshold: float, ffmpeg_bin: str, scan: _Scan | None) -> list[float]:
    cmd = [
        ffmpeg_bin, "-hide_banner", "-loglevel", "info", "-i", str(src), "-an",
        "-vf", f"scale=320:-2,select='gt(scene,{scene_threshold})',showinfo",
        "-f", "null", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg failed (code {proc.returncode}): {proc.stderr.strip()[-400:]}")
    hard = [float(m.group(1)) for line in proc.stderr.splitlines() if "showinfo" in line for m in _PTS_RE.finditer(line)]
    times = sorted(set(round(t, 3) for t in hard))
    if scan is not None:
        times += [t for t in _soft_cuts(scan) if all(abs(t - c) > 0.25 for c in times)]
    return sorted(times)


def _given_cuts(cut_times: Sequence[float], duration: float | None) -> list[float]:
    """Sorted unique cut times; the start and end of the video are not cuts."""
    last = duration - 0.05 if duration is not None else float("inf")
    times = sorted({round(float(t), 3) for t in cut_times})
    if any(not np.isfinite(t) or t < 0 for t in times):
        raise ValueError("cut_times must be non-negative numbers (seconds).")
    kept = [t for t in times if 0.05 < t < last]
    if not kept:
        raise ValueError("cut_times has no time inside the video.")
    return kept


# Smallest picture change (thumbnail scale) that counts as a cut.
_CUT_JUMP = 0.06
# A cut is looked for this far around its stated time; a dissolve may last this long.
_CUT_SEARCH_SEC = 0.35
_MAX_TRANSITION_SEC = 1.0


@dataclass
class _Split:
    before: list[Image.Image]
    after: list[Image.Image]
    # Size of the picture change across the cut; below `_CUT_JUMP` no cut was found.
    jump: float
    # Blended frames between the two shots, left out of both sides.
    blended: int = 0


def _split_at_cut(
    frames: list[Image.Image], expected_index: int, frames_per_side: int, rate: float = 12.0, fps: float = 12.0
) -> _Split:
    """Split a burst (sampled at `rate`) into the frames before and after the cut.

    `expected_index` is the first frame after the cut according to the detector or the user.
    The real cut is the strong change closest to it, not simply the biggest change in the
    burst: two cuts can lie within the same half second. A dissolve is measured by how much
    of the new shot each frame already contains, and its blended frames are dropped. Each
    side is sampled at `fps` and never reaches across a neighbouring cut.
    """
    n = len(frames)
    if n < 2:
        return _Split([], [], 0.0)
    x = np.stack(
        [np.asarray(f.resize((64, 36), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0 for f in frames]
    )

    def diff(i: int, j: int) -> float:
        return float(np.abs(x[min(j, n - 1)] - x[max(i, 0)]).mean())

    # Compare across a short gap so that a dissolve of ~0.1 s counts in full.
    h = max(1, int(round(0.07 * rate)))
    reach = max(1, int(round(_CUT_SEARCH_SEC * rate)))
    places = range(max(1, expected_index - reach), min(n - 1, expected_index + reach) + 1)
    if not places:
        return _Split([], [], 0.0)
    size = {p: diff(p - 1 - h, p + h) for p in places}
    peak = max(size.values())
    strong = [p for p in places if size[p] >= max(_CUT_JUMP, 0.8 * peak)]
    if strong:
        centre = min(strong, key=lambda p: (abs(p - expected_index), -size[p]))
        # Widen until both ends show a pure shot (a long dissolve is still mixing further out).
        widest = max(h, int(round(_MAX_TRANSITION_SEC / 2.0 * rate)))
        full = max(diff(centre - 1 - k, centre + k) for k in range(h, widest + 1))
        half = next(k for k in range(h, widest + 1) if diff(centre - 1 - k, centre + k) >= 0.85 * full)
        a, b = max(0, centre - 1 - half), min(n - 1, centre + half)
        delta = x[b] - x[a]
        mix = ((x[a : b + 1] - x[a]) * delta).sum(axis=(1, 2, 3)) / max(1e-9, float((delta * delta).sum()))
        new = a + int(np.argmax(mix >= 0.5))
        last_old, first_new = new - 1, new
        while last_old > a and mix[last_old - a] > 0.06:
            last_old -= 1
        while first_new < b and mix[first_new - a] < 0.94:
            first_new += 1
        # A longer dissolve goes on beyond that window: follow it while the picture keeps
        # drifting steadily from the old shot towards the new one.
        energy = max(1e-9, float((delta * delta).sum()))
        limit = int(round(_MAX_TRANSITION_SEC * rate))
        while first_new + 1 < n and first_new - last_old <= limit:
            if not 0.03 <= float(((x[first_new + 1] - x[first_new]) * delta).sum()) / energy <= 0.3:
                break
            first_new += 1
        while last_old > 0 and first_new - last_old <= limit:
            if not 0.03 <= float(((x[last_old] - x[last_old - 1]) * delta).sum()) / energy <= 0.3:
                break
            last_old -= 1
        jump = diff(last_old, first_new)
    else:
        first_new = min(max(expected_index, 1), n - 1)
        last_old, jump = first_new - 1, peak

    def side(start: int, sign: int) -> list[Image.Image]:
        picked = [start]
        # A neighbouring cut is a change of comparable size; ordinary motion is far smaller.
        other = max(_CUT_JUMP, 0.4 * jump)
        for k in range(1, frames_per_side):
            i = start + sign * int(round(k * rate / fps))
            if not 0 <= i < n or diff(min(i, picked[-1]), max(i, picked[-1])) >= other:
                break
            picked.append(i)
        return [frames[i] for i in sorted(picked)]

    return _Split(side(last_old, -1), side(first_new, 1), jump, first_new - last_old - 1)


def continuity_report(
    video_path: str | Path,
    output_dir: str | Path,
    frames_per_side: int = 5,
    fps: float = 12.0,
    scene_threshold: float = 0.3,
    max_cuts: int | None = 12,
    config: GhostConfig | None = None,
    track_config: TrackConfig | None = None,
    ffmpeg_path: str | None = None,
    cut_times: Sequence[float] | None = None,
    soft_cuts: bool = True,
    sheet: bool = False,
) -> ContinuityReport:
    """Analyse motion continuity across every cut of a video.

    For each cut, `frames_per_side` frames before and after it (sampled at `fps`) are
    turned into a side-by-side A|B trajectory image saved to `output_dir`.

    With `cut_times` (seconds, e.g. from an edit list) exactly those joins are analysed, all of
    them: detection is skipped and `max_cuts` does not apply. A time may mark the start, middle
    or end of a dissolve. `sheet` also writes overview images with eight A|B pairs each.
    """
    if frames_per_side < 3:
        raise ValueError("frames_per_side must be >= 3 (direction needs at least 3 frames).")
    if fps <= 0:
        raise ValueError("fps must be positive.")
    src = Path(video_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Video file not found: {src}")
    ffmpeg_bin = _resolve_ffmpeg(ffmpeg_path)
    duration = _probe_duration_sec(src, ffmpeg_bin)
    if cut_times is not None:
        found = selected = _given_cuts(cut_times, duration)
    else:
        found = detect_cuts(src, scene_threshold, ffmpeg_path, soft_cuts)
        selected = found if not (max_cuts and max_cuts > 0) else found[:max_cuts]
    cfg = config or GhostConfig()
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = "jpg" if cfg.output_format.upper() in {"JPG", "JPEG"} else cfg.output_format.lower()
    report = ContinuityReport(
        video_path=str(src), output_dir=str(out_dir), fps=fps,
        frames_per_side=frames_per_side, cut_count=len(found),
        ignored_cut_times=sorted({round(float(t), 3) for t in cut_times or ()} - set(found)),
    )
    # Each side fills half of the picture, so there is no point in decoding more than that.
    side_w = max(320, (cfg.max_width if (cfg.max_width and cfg.max_width > 0) else 1280) // 2)
    # Dissolves are a few frames long: look at every source frame, then sample at `fps`.
    rate = max(fps, min(30.0, _probe_fps(src, ffmpeg_bin) or 24.0))
    span = _CUT_SEARCH_SEC + _MAX_TRANSITION_SEC / 2.0 + (frames_per_side + 1) / fps
    pairs: list[tuple[str, Image.Image]] = []

    for number, t_cut in enumerate(selected, start=1):
        entry: dict = {"index": number, "cut_sec": round(t_cut, 3)}
        start = max(0.0, t_cut - span)
        burst = extract_burst(src, start, int(round((t_cut - start + span) * rate)), rate, side_w, ffmpeg_path)
        split = _split_at_cut(burst, int(round((t_cut - start) * rate)), frames_per_side, rate, fps)
        found_cut = split.jump >= _CUT_JUMP
        entry["cut_found"] = found_cut
        if found_cut:
            entry["transition_sec"] = round(split.blended / rate, 3)
        if len(split.before) < 3 or len(split.after) < 3 or not (found_cut or cut_times is not None):
            entry.update({"skipped": True, "reason": "切点前后同一镜头内的可用帧不足 3 帧（镜头太短、贴近片头片尾，或 fps 不合适）"})
            report.cuts.append(entry)
            continue

        result: CutContinuityResult = compare_cut(split.before, split.after, cfg, track_config)
        out_file = out_dir / f"cut_{number:03d}_{int(round(t_cut * 1000)):07d}ms.{ext}"
        _save_image(result.image, out_file, cfg)
        entry.update({"path": str(out_file), **result.to_dict()})
        if not found_cut:
            # Continuity "across" a time without a cut is no statement about an edit.
            entry["verdict"] = "no_cut"
            entry["hint"] = f"该时间点附近没有发现画面切换，按给定时间直接分成前后两段；{entry['hint']}"
        report.cuts.append(entry)
        report.output_paths.append(str(out_file))
        if sheet:
            pairs.append((f"{number}  {t_cut:.1f}s", result.image))

    for k in range(0, len(pairs), _PAIRS_PER_SHEET):
        chunk = pairs[k : k + _PAIRS_PER_SHEET]
        image = contact_sheet([im for _, im in chunk], [name for name, _ in chunk], cols=2, size=_PAIR_SHEET_SIZE)
        out_file = out_dir / f"cuts_sheet_{k // _PAIRS_PER_SHEET + 1:02d}.{ext}"
        _save_image(image, out_file, cfg)
        report.sheet_paths.append(str(out_file))
    return report


_PAIRS_PER_SHEET = 8
_PAIR_SHEET_SIZE = 1600
