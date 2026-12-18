"""MCP Server for Ghost Vision (supports both mcp 1.x and mcp 2.x).

Returns both JSON metadata (including `motion_hint`) and optional direct
`ImageContent` payloads so Vision-Language Models can see live screen/image
ghost frames in a single tool round-trip.
"""

from __future__ import annotations

import base64
import json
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
from .sheets import SHEET_PROMPT_ZH, shot_sheets
from .trajectory import TRAJECTORY_PROMPT_EN, TRAJECTORY_PROMPT_ZH, compose_trajectory
from .video import extract_ghost_frames_from_video


def _import_mcp_server_class():
    """Import MCPServer (mcp>=2.x) with fallback to FastMCP (mcp 1.x)."""
    try:
        from mcp.server.mcpserver import MCPServer  # type: ignore[import-not-found]

        return MCPServer
    except ImportError:
        pass

    try:
        from mcp.server.fastmcp import FastMCP  # type: ignore[import-not-found]

        return FastMCP
    except ImportError as exc:
        raise RuntimeError(
            "MCP server requires the 'mcp' package (1.x or 2.x). "
            "Install with: pip install ghost-vision[mcp]"
        ) from exc


def _format_for(path: Path) -> tuple[str, str]:
    """Image format and MIME type implied by the output path suffix."""
    suffix = path.suffix.lower()
    if suffix == ".png":
        return "PNG", "image/png"
    if suffix == ".webp":
        return "WEBP", "image/webp"
    if suffix in (".jpg", ".jpeg"):
        return "JPEG", "image/jpeg"
    raise ValueError(f"Unsupported output suffix {suffix!r}: use .jpg, .jpeg, .png or .webp")


def _save_by_suffix(img: Image.Image, path: Path, quality: int) -> None:
    fmt, _ = _format_for(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "JPEG":
        img.save(path, format="JPEG", quality=quality, optimize=True)
    else:
        img.save(path, format=fmt)


def _build_image_response(payload: dict, image_paths: Path | list[Path], return_image: bool):
    text_json = json.dumps(payload, ensure_ascii=False, indent=2)
    if not return_image:
        return text_json

    try:
        from mcp.types import ImageContent, TextContent  # type: ignore[import-not-found]
    except ImportError:
        return text_json

    paths = [image_paths] if isinstance(image_paths, Path) else list(image_paths)
    content: list = [TextContent(type="text", text=text_json)]
    for image_path in paths:
        b64_data = base64.b64encode(image_path.read_bytes()).decode("ascii")
        content.append(ImageContent(type="image", data=b64_data, mimeType=_format_for(image_path)[1]))
    return content


def create_server():
    server_cls = _import_mcp_server_class()
    mcp = server_cls("ghost-vision")

    @mcp.tool()
    def get_ghost_vision_prompt(lang: str = "zh", kind: str = "ghost") -> str:
        """Return the prompt explaining how to read Ghost Vision images.

        kind="ghost" for 3-frame ghost images, kind="trajectory" for trajectory and A|B continuity images.
        """
        english = lang.lower().startswith("en")
        if kind == "trajectory":
            return TRAJECTORY_PROMPT_EN if english else TRAJECTORY_PROMPT_ZH
        return VLM_SYSTEM_PROMPT_EN if english else VLM_SYSTEM_PROMPT_ZH

    @mcp.tool()
    def ghost_from_video(
        video_path: str,
        output_dir: str,
        fps: float = 8.0,
        stride: int = 1,
        max_frames: int = 12,
        seek_mode: str = "auto",
        start_sec: float | None = None,
        end_sec: float | None = None,
        mode: str = "diff",
        adaptive: bool = True,
        enable_tint: bool = False,
        max_width: int = 960,
        ffmpeg_path: str | None = None,
    ) -> str:
        """Extract frames from a video and compose Ghost Vision 2.0 motion frames.

        Automatically uses fast timestamp seeking on long videos to avoid writing thousands of PNGs.
        Returns JSON with generated output paths, per-frame `motion_hint`, and reading guide.
        To review a whole multi-shot video with few images, use `ghost_shot_sheets` instead.
        """
        cfg = GhostConfig(
            mode="blend" if mode == "blend" else "diff",
            adaptive=adaptive,
            enable_tint=enable_tint,
            max_width=max_width if max_width > 0 else None,
        )
        res = extract_ghost_frames_from_video(
            video_path=video_path,
            output_dir=output_dir,
            fps=fps,
            stride=stride,
            max_frames=max_frames if max_frames > 0 else None,
            seek_mode=seek_mode,
            start_sec=start_sec,
            end_sec=end_sec,
            config=cfg,
            ffmpeg_path=ffmpeg_path,
        )
        return json.dumps(
            {
                "video_path": res.video_path,
                "output_dir": res.output_dir,
                "fps": res.fps,
                "fast_seek_used": res.fast_seek_used,
                "raw_frame_count": res.raw_frame_count,
                "output_paths": res.output_paths,
                "scene_cut_indices": res.scene_cut_indices,
                "frames": res.frames_meta,
                "reading_guide": VLM_SYSTEM_PROMPT_ZH,
            },
            ensure_ascii=False,
            indent=2,
        )

    @mcp.tool()
    def ghost_from_images(
        image_paths: list[str],
        output_path: str,
        mode: str = "diff",
        adaptive: bool = True,
        enable_tint: bool = False,
        max_width: int = 960,
        return_image: bool = True,
    ):
        """Compose 1..N chronological images (oldest -> newest) into a Ghost Vision 2.0 image."""
        if not image_paths:
            raise ValueError("image_paths must not be empty.")
        cfg = GhostConfig(
            mode="blend" if mode == "blend" else "diff",
            adaptive=adaptive,
            enable_tint=enable_tint,
            max_width=max_width if max_width > 0 else None,
        )
        imgs = []
        try:
            for p in image_paths:
                imgs.append(Image.open(p).convert("RGB"))
            res = compose_ghost_result(imgs, config=cfg)
        finally:
            for im in imgs:
                im.close()

        out = Path(output_path).expanduser().resolve()
        _save_by_suffix(res.image, out, cfg.jpeg_quality)

        payload = {
            "output_path": str(out),
            "source_count": len(image_paths),
            "mode_used": res.mode_used,
            "scene_cut": res.scene_cut,
            "motion_hint": res.motion.hint,
            "motion_detail": res.motion.to_dict(),
            "reading_guide": VLM_SYSTEM_PROMPT_ZH,
        }
        return _build_image_response(payload, out, return_image=return_image)

    @mcp.tool()
    def ghost_capture_screen(
        output_path: str,
        interval_sec: float = 0.25,
        monitor: int = 1,
        mode: str = "diff",
        adaptive: bool = True,
        enable_tint: bool = False,
        max_width: int = 960,
        return_image: bool = True,
    ):
        """Capture 3 consecutive screen frames and return one live Ghost Vision 2.0 snapshot."""
        cfg = GhostConfig(
            mode="blend" if mode == "blend" else "diff",
            adaptive=adaptive,
            enable_tint=enable_tint,
            max_width=max_width if max_width > 0 else None,
        )
        # Save in the format the suffix promises (and reject unsupported suffixes up front).
        cfg.output_format = _format_for(Path(output_path))[0]
        res = capture_live_ghost_result(
            output_path=output_path,
            interval_sec=interval_sec,
            monitor=monitor,
            config=cfg,
        )
        payload = {
            "output_path": res.output_path,
            "interval_sec": interval_sec,
            "mode_used": res.mode_used,
            "scene_cut": res.scene_cut,
            "motion_hint": res.motion_hint,
            "motion_detail": res.motion_detail,
            "reading_guide": VLM_SYSTEM_PROMPT_ZH,
        }
        return _build_image_response(payload, Path(res.output_path), return_image=return_image)

    @mcp.tool()
    def ghost_trajectory(
        output_path: str,
        image_paths: list[str] | None = None,
        video_path: str | None = None,
        at_sec: float = 0.0,
        frames: int = 6,
        fps: float = 12.0,
        annotate: bool = True,
        max_width: int = 960,
        return_image: bool = True,
        ffmpeg_path: str | None = None,
    ):
        """Compose 3..8 chronological frames into ONE trajectory image with numbered object paths.

        Give either `image_paths` (oldest -> newest) or `video_path` + `at_sec` (burst start).
        Returns per-object direction, displacement, speed trend and hitch notes in `tracks`.
        """
        cfg = GhostConfig(max_width=max_width if max_width > 0 else None)
        out = Path(output_path).expanduser().resolve()
        cfg.output_format = _format_for(out)[0]
        if video_path:
            res = trajectory_from_video(
                video_path=video_path,
                output_path=out,
                at_sec=at_sec,
                frame_count=frames,
                fps=fps,
                config=cfg,
                ffmpeg_path=ffmpeg_path,
                annotate=annotate,
            )
        else:
            if not image_paths:
                raise ValueError("Provide image_paths or video_path.")
            imgs = []
            try:
                for p in image_paths:
                    imgs.append(Image.open(p).convert("RGB"))
                res = compose_trajectory(imgs, config=cfg, annotate=annotate)
            finally:
                for im in imgs:
                    im.close()
            _save_by_suffix(res.image, out, cfg.jpeg_quality)

        payload = {
            "output_path": str(out),
            "motion_hint": res.hint,
            **res.to_dict(),
            "reading_guide": TRAJECTORY_PROMPT_ZH,
        }
        return _build_image_response(payload, out, return_image=return_image)

    @mcp.tool()
    def ghost_cut_continuity(
        video_path: str,
        output_dir: str,
        frames_per_side: int = 5,
        fps: float = 12.0,
        scene_threshold: float = 0.3,
        max_cuts: int = 12,
        max_width: int = 960,
        max_inline_images: int = 4,
        ffmpeg_path: str | None = None,
        cut_times: list[float] | None = None,
        soft_cuts: bool = True,
        sheet: bool = False,
    ):
        """Check motion continuity across the cuts of a video (max_cuts=0 means all cuts).

        Hard cuts and short dissolves (up to ~0.25 s) are detected automatically; soft_cuts=False keeps
        hard cuts only. If the edit list is known, pass `cut_times` in seconds: exactly those joins are
        analysed, all of them. sheet=True packs 8 cuts into one overview image and returns those
        inline with a short JSON; use it for more than a few cuts.

        For each cut writes a side-by-side image (A = just before the cut, B = just after) and a
        verdict: consistent / reversed / changed / motion_starts / motion_stops / different_kind /
        no_motion / unclear (too busy to track) / no_cut (nothing changes at a given time), plus a speed ratio. The first `max_inline_images` images are returned inline.
        """
        cfg = GhostConfig(max_width=max_width if max_width > 0 else None)
        report = continuity_report(
            video_path=video_path,
            output_dir=output_dir,
            frames_per_side=frames_per_side,
            fps=fps,
            scene_threshold=scene_threshold,
            max_cuts=max_cuts if max_cuts > 0 else None,
            config=cfg,
            ffmpeg_path=ffmpeg_path,
            cut_times=cut_times or None,  # some clients send [] for "not given"
            soft_cuts=soft_cuts,
            sheet=sheet,
        )
        payload = {
            **(report.summary() if sheet else report.to_dict()),
            "reading_guide": TRAJECTORY_PROMPT_ZH,
        }
        images = report.sheet_paths if sheet else report.output_paths
        inline = [Path(p) for p in images[: max(0, max_inline_images)]]
        return _build_image_response(payload, inline, return_image=bool(inline))

    @mcp.tool()
    def ghost_shot_sheets(
        video_path: str,
        output_dir: str,
        cut_times: list[float] | None = None,
        rows: int = 2,
        cols: int = 3,
        fps: float = 8.0,
        scene_threshold: float = 0.3,
        sheet_size: int = 1600,
        max_inline_images: int = 4,
        ffmpeg_path: str | None = None,
    ):
        """Review a whole video: ONE overview image per shot, a rows x cols grid of ghost frames.

        Shots are split at `cut_times` (seconds) or at automatically detected cuts; a single-shot clip
        gives one sheet. Each tile shows the busiest moment of its time slice, labelled "shot-tile time".
        All sheets are written to output_dir (see `path` of each shot), per-tile details to
        `details_file`; the first `max_inline_images` are
        also returned inline.
        """
        report = shot_sheets(
            video_path=video_path,
            output_dir=output_dir,
            cut_times=cut_times or None,  # some clients send [] for "not given"
            rows=rows,
            cols=cols,
            fps=fps,
            scene_threshold=scene_threshold,
            sheet_size=sheet_size,
            ffmpeg_path=ffmpeg_path,
        )
        details = Path(report.output_dir) / "shot_sheets.json"
        details.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        payload = {**report.summary(), "details_file": str(details), "reading_guide": SHEET_PROMPT_ZH}
        inline = [Path(p) for p in report.output_paths[: max(0, max_inline_images)]]
        return _build_image_response(payload, inline, return_image=bool(inline))

    return mcp


def main() -> None:
    server = create_server()
    server.run()


if __name__ == "__main__":
    main()
