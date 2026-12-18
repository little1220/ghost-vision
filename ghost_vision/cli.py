"""Command-line interface for Ghost Vision."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

from .core import (
    GhostConfig,
    VLM_SYSTEM_PROMPT_EN,
    VLM_SYSTEM_PROMPT_ZH,
    compose_ghost_result,
)
from .continuity import continuity_report, trajectory_from_video
from .screen import capture_live_ghost_result
from .sheets import shot_sheets
from .trajectory import TRAJECTORY_PROMPT_EN, TRAJECTORY_PROMPT_ZH, compose_trajectory
from .video import extract_ghost_frames_from_video


def _parse_float_tuple(text: str) -> tuple[float, ...]:
    return tuple(float(part.strip()) for part in text.split(",") if part.strip())


def _parse_region(text: str | None) -> tuple[int, int, int, int] | None:
    if not text:
        return None
    parts = [int(p.strip()) for p in text.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("region must be 'left,top,width,height'")
    return (parts[0], parts[1], parts[2], parts[3])


def _parse_times(text: str) -> list[float]:
    try:
        return list(_parse_float_tuple(text))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated seconds, e.g. 3.9,9.8,18.7") from exc


def _add_common_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--mode",
        choices=["diff", "blend"],
        default="diff",
        help="Compositing mode: 'diff' (v0.2 solid subject + cyan/violet trails) or 'blend' (55/30/15)",
    )
    parser.add_argument(
        "--no-adaptive",
        action="store_true",
        help="Disable 3-tier adaptive routing (static passthrough, strip on cuts, strip/grid on zooms)",
    )
    parser.add_argument(
        "--no-strip",
        action="store_true",
        help="Never tile frames: newest frame on hard cuts, ghost image on zooms, instead of a strip/grid",
    )
    parser.add_argument(
        "--weights",
        type=_parse_float_tuple,
        default=(0.55, 0.30, 0.15),
        help="Comma-separated blend weights from newest to oldest (default: 0.55,0.30,0.15)",
    )
    parser.add_argument(
        "--blur",
        type=_parse_float_tuple,
        default=(0.0, 0.0, 1.2),
        help="Comma-separated Gaussian blur radii from newest to oldest (default: 0.0,0.0,1.2)",
    )
    parser.add_argument(
        "--tint",
        action="store_true",
        help="In 'blend' mode, apply subtle cool tint to the oldest ghost frame",
    )
    parser.add_argument(
        "--scene-cut",
        type=float,
        default=0.32,
        help="Hard scene-cut threshold in [0, 1] (default: 0.32)",
    )
    parser.add_argument(
        "--max-width",
        type=int,
        default=960,
        help="Max output image width in pixels; 0 disables resizing (default: 960)",
    )
    parser.add_argument(
        "--format",
        choices=["JPEG", "PNG", "WEBP"],
        default="JPEG",
        help="Output image format (default: JPEG)",
    )
    parser.add_argument(
        "--quality",
        type=int,
        default=85,
        help="JPEG quality 1-95 (default: 85)",
    )


def _config_from_args(args: argparse.Namespace) -> GhostConfig:
    return GhostConfig(
        mode=args.mode,
        adaptive=not args.no_adaptive,
        strip_on_scene_cut=not args.no_strip,
        tile_on_wide_change=not args.no_strip,
        weights=args.weights,
        blur_radii=args.blur,
        enable_tint=args.tint,
        scene_cut_threshold=args.scene_cut,
        max_width=args.max_width if args.max_width > 0 else None,
        output_format=args.format,
        jpeg_quality=args.quality,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ghost-vision",
        description="Temporal motion-ghosting, trajectory and cut-continuity preprocessor for VLMs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # video
    p_video = sub.add_parser("video", help="Extract motion-ghosted frames from a video file")
    p_video.add_argument("input", help="Path to input video file")
    p_video.add_argument("-o", "--output-dir", required=True, help="Output directory")
    p_video.add_argument("--fps", type=float, default=8.0, help="Extraction FPS (default: 8.0)")
    p_video.add_argument("--stride", type=int, default=1, help="Emit 1 ghost frame every N frames")
    p_video.add_argument("--max-frames", type=int, default=None, help="Cap total output frames (controls fast-seek sample points)")
    p_video.add_argument(
        "--seek-mode",
        choices=["auto", "fast", "full"],
        default="auto",
        help="Frame extraction strategy: auto (default), fast (timestamp seek), or full (continuous decode)",
    )
    p_video.add_argument("--start-sec", type=float, default=None, help="Optional clip start time in seconds")
    p_video.add_argument("--end-sec", type=float, default=None, help="Optional clip end time in seconds")
    p_video.add_argument("--ffmpeg-path", default=None, help="Explicit ffmpeg executable path")
    _add_common_config_args(p_video)

    # images
    p_images = sub.add_parser(
        "images", help="Compose 1..N chronological images (oldest -> newest) into one ghost frame"
    )
    p_images.add_argument("inputs", nargs="+", help="Image paths ordered oldest -> newest")
    p_images.add_argument("-o", "--output", required=True, help="Output image path")
    _add_common_config_args(p_images)

    # screen
    p_screen = sub.add_parser(
        "screen", help="Capture live screen burst into a single motion-ghosted snapshot"
    )
    p_screen.add_argument("-o", "--output", required=True, help="Output image path")
    p_screen.add_argument(
        "--interval", type=float, default=0.25, help="Seconds between captures (default: 0.25)"
    )
    p_screen.add_argument("--monitor", type=int, default=1, help="1-based monitor index")
    p_screen.add_argument(
        "--region",
        type=_parse_region,
        default=None,
        help="Optional capture box 'left,top,width,height'",
    )
    _add_common_config_args(p_screen)

    # trajectory
    p_traj = sub.add_parser(
        "trajectory",
        help="Compose 3..8 chronological frames into one image with numbered object paths",
    )
    p_traj.add_argument("inputs", nargs="*", help="Image paths ordered oldest -> newest")
    p_traj.add_argument("--video", default=None, help="Take the frames from this video instead of images")
    p_traj.add_argument("--at", type=float, default=0.0, help="Video timestamp in seconds where the burst starts")
    p_traj.add_argument("--frames", type=int, default=6, help="Frames to take from the video, 3..12 (default: 6)")
    p_traj.add_argument("--fps", type=float, default=12.0, help="Sampling FPS for --video (default: 12)")
    p_traj.add_argument("--no-annotate", action="store_true", help="Do not draw numbered dots and arrows")
    p_traj.add_argument("--ffmpeg-path", default=None, help="Explicit ffmpeg executable path")
    p_traj.add_argument("-o", "--output", required=True, help="Output image path")
    _add_common_config_args(p_traj)

    # continuity
    p_cont = sub.add_parser(
        "continuity",
        help="Check motion continuity across every cut of a video (A|B image + verdict per cut)",
    )
    p_cont.add_argument("input", help="Path to input video file")
    p_cont.add_argument("-o", "--output-dir", required=True, help="Output directory")
    p_cont.add_argument("--frames-per-side", type=int, default=5, help="Frames before/after each cut (default: 5)")
    p_cont.add_argument("--fps", type=float, default=12.0, help="Sampling FPS around cuts (default: 12)")
    p_cont.add_argument("--scene-threshold", type=float, default=0.3, help="FFmpeg scene score for a cut (default: 0.3)")
    p_cont.add_argument("--max-cuts", type=int, default=12, help="Analyse at most this many cuts; 0 = all (default: 12)")
    p_cont.add_argument(
        "--cut-times",
        type=_parse_times,
        default=None,
        help="Comma-separated cut times in seconds; analyses all of them instead of detecting cuts",
    )
    p_cont.add_argument("--hard-cuts-only", action="store_true", help="Do not detect short dissolves")
    p_cont.add_argument("--sheet", action="store_true", help="Also write overview images with 8 cuts each")
    p_cont.add_argument("--ffmpeg-path", default=None, help="Explicit ffmpeg executable path")
    _add_common_config_args(p_cont)

    # sheets
    p_sheets = sub.add_parser("sheets", help="One overview image per shot: a small grid of ghost frames")
    p_sheets.add_argument("input", help="Path to input video file")
    p_sheets.add_argument("-o", "--output-dir", required=True, help="Output directory")
    p_sheets.add_argument(
        "--cut-times",
        type=_parse_times,
        default=None,
        help="Comma-separated shot boundaries in seconds (default: detect them)",
    )
    p_sheets.add_argument("--rows", type=int, default=2, help="Tile rows per sheet (default: 2)")
    p_sheets.add_argument("--cols", type=int, default=3, help="Tile columns per sheet (default: 3)")
    p_sheets.add_argument("--fps", type=float, default=8.0, help="Sampling FPS inside a tile (default: 8)")
    p_sheets.add_argument("--scene-threshold", type=float, default=0.3, help="FFmpeg scene score for a cut (default: 0.3)")
    p_sheets.add_argument("--sheet-size", type=int, default=1600, help="Longest side of a sheet in pixels (default: 1600)")
    p_sheets.add_argument("--ffmpeg-path", default=None, help="Explicit ffmpeg executable path")
    p_sheets.add_argument("--format", choices=["JPEG", "PNG", "WEBP"], default="JPEG", help="Output image format (default: JPEG)")
    p_sheets.add_argument("--quality", type=int, default=85, help="JPEG quality 1-95 (default: 85)")

    # prompt
    p_prompt = sub.add_parser("prompt", help="Print ready-to-use VLM system prompt hint")
    p_prompt.add_argument("--lang", choices=["zh", "en"], default="zh")
    p_prompt.add_argument(
        "--kind",
        choices=["ghost", "trajectory"],
        default="ghost",
        help="'ghost' for 3-frame ghost images, 'trajectory' for trajectory / A|B continuity images",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return _run(parser, args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"ghost-vision: error: {exc}", file=sys.stderr)
        return 2


def _run(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:

    if args.command == "prompt":
        if args.kind == "trajectory":
            print(TRAJECTORY_PROMPT_ZH if args.lang == "zh" else TRAJECTORY_PROMPT_EN)
        else:
            print(VLM_SYSTEM_PROMPT_ZH if args.lang == "zh" else VLM_SYSTEM_PROMPT_EN)
        return 0

    if args.command == "sheets":
        sheets = shot_sheets(
            video_path=args.input,
            output_dir=args.output_dir,
            cut_times=args.cut_times,
            rows=args.rows,
            cols=args.cols,
            fps=args.fps,
            scene_threshold=args.scene_threshold,
            sheet_size=args.sheet_size,
            config=GhostConfig(output_format=args.format, jpeg_quality=args.quality),
            ffmpeg_path=args.ffmpeg_path,
        )
        report_file = Path(sheets.output_dir) / "shot_sheets.json"
        report_file.write_text(json.dumps(sheets.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Wrote {len(sheets.output_paths)} sheets for {len(sheets.shots)} shots; report: {report_file}")
        return 0

    cfg = _config_from_args(args)

    if args.command == "video":
        res = extract_ghost_frames_from_video(
            video_path=args.input,
            output_dir=args.output_dir,
            fps=args.fps,
            stride=args.stride,
            max_frames=args.max_frames,
            seek_mode=args.seek_mode,
            start_sec=args.start_sec,
            end_sec=args.end_sec,
            config=cfg,
            ffmpeg_path=args.ffmpeg_path,
        )
        seek_note = " [fast-seek]" if res.fast_seek_used else ""
        print(
            f"Generated {len(res.output_paths)} ghost frames{seek_note} "
            f"(decoded {res.raw_frame_count} raw frames, {len(res.scene_cut_indices)} scene cuts) "
            f"in {res.output_dir}"
        )
        return 0

    if args.command == "images":
        imgs = []
        try:
            for p in args.inputs:
                imgs.append(Image.open(p).convert("RGB"))
            res = compose_ghost_result(imgs, config=cfg)
        finally:
            for im in imgs:
                im.close()

        out = Path(args.output).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        if cfg.output_format == "JPEG":
            res.image.save(out, format="JPEG", quality=cfg.jpeg_quality, optimize=True)
        else:
            res.image.save(out, format=cfg.output_format)
        print(f"Saved ghost frame ({res.mode_used}) to {out}")
        print(f"Motion hint: {res.motion.hint}")
        return 0

    if args.command == "trajectory":
        out = Path(args.output).expanduser().resolve()
        if args.video:
            if not 3 <= args.frames <= 12:
                parser.error("--frames must be between 3 and 12")
            res = trajectory_from_video(
                video_path=args.video,
                output_path=out,
                at_sec=args.at,
                frame_count=args.frames,
                fps=args.fps,
                config=cfg,
                ffmpeg_path=args.ffmpeg_path,
                annotate=not args.no_annotate,
            )
        else:
            if not args.inputs:
                parser.error("trajectory needs image paths or --video")
            imgs = []
            try:
                for p in args.inputs:
                    imgs.append(Image.open(p).convert("RGB"))
                res = compose_trajectory(imgs, config=cfg, annotate=not args.no_annotate)
            finally:
                for im in imgs:
                    im.close()
            out.parent.mkdir(parents=True, exist_ok=True)
            if cfg.output_format == "JPEG":
                res.image.save(out, format="JPEG", quality=cfg.jpeg_quality, optimize=True)
            else:
                res.image.save(out, format=cfg.output_format)
        print(f"Saved trajectory frame ({res.mode_used}) to {out}")
        print(f"Motion hint: {res.hint}")
        return 0

    if args.command == "continuity":
        report = continuity_report(
            video_path=args.input,
            output_dir=args.output_dir,
            frames_per_side=args.frames_per_side,
            fps=args.fps,
            scene_threshold=args.scene_threshold,
            max_cuts=args.max_cuts if args.max_cuts > 0 else None,
            config=cfg,
            ffmpeg_path=args.ffmpeg_path,
            cut_times=args.cut_times,
            soft_cuts=not args.hard_cuts_only,
            sheet=args.sheet,
        )
        report_file = Path(report.output_dir) / "continuity_report.json"
        report_file.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Found {report.cut_count} cuts, analysed {len(report.cuts)}; report: {report_file}")
        for cut in report.cuts:
            note = cut.get("hint") or cut.get("reason", "")
            print(f"  cut {cut['index']:>2d} @ {cut['cut_sec']:>7.2f}s  {cut.get('verdict', 'skipped'):<14s} {note}")
        return 0

    if args.command == "screen":
        res = capture_live_ghost_result(
            output_path=args.output,
            interval_sec=args.interval,
            monitor=args.monitor,
            region=args.region,
            config=cfg,
        )
        print(f"Saved live screen ghost frame ({res.mode_used}) to {res.output_path}")
        print(f"Motion hint: {res.motion_hint}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
