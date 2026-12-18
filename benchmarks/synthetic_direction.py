"""Synthetic ground-truth benchmark for object-level direction tracking.

Usage: python benchmarks/synthetic_direction.py [--trials 5] [--video clip.mp4]

Each scene is a textured background with one ball moving in a known direction.
Reports how often `track_objects` names the right 8-way direction, split by
object size, frame count and whether the camera is panning at the same time.

With --video the ball is drawn over consecutive frames of a real clip instead, so
grain, compression noise and whatever already moves in that footage are included.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from PIL import Image, ImageDraw

from ghost_vision.core import analyze_motion
from ghost_vision.trajectory import track_objects

W, H = 960, 540
DIRS = {
    "向右": (1, 0), "向右上": (1, -1), "向上": (0, -1), "向左上": (-1, -1),
    "向左": (-1, 0), "向左下": (-1, 1), "向下": (0, 1), "向右下": (1, 1),
}


def make_texture(rng: np.random.Generator, margin: int = 400) -> Image.Image:
    small = rng.integers(0, 255, ((H + margin) // 8, (W + margin) // 8, 3)).astype(np.uint8)
    return Image.fromarray(small).resize((W + margin, H + margin), Image.Resampling.BICUBIC)


def render(tex: Image.Image, cam: tuple[int, int], ball: tuple[float, float], r: int) -> Image.Image:
    im = tex.crop((200 + cam[0], 200 + cam[1], 200 + cam[0] + W, 200 + cam[1] + H))
    x, y = ball
    ImageDraw.Draw(im).ellipse((x - r, y - r, x + r, y + r), fill=(250, 220, 40))
    return im


def run(trials: int) -> None:
    rng = np.random.default_rng(1234)
    print(f"{'scene':22s} {'correct':>8s} {'wrong':>6s} {'missed':>7s}   {'v0.2.1 global hint correct':>26s}")
    for n_frames in (3, 6):
        for pan in (0, 14):
            for r in (12, 20, 40, 80):
                ok = wrong = ok_old = total = 0
                for name, (ux, uy) in DIRS.items():
                    for _ in range(trials):
                        tex = make_texture(rng)
                        step = float(rng.integers(max(18, r // 2), 70))
                        norm = (ux * ux + uy * uy) ** 0.5
                        vx, vy = ux / norm * step, uy / norm * step
                        cx = float(rng.integers(300, 660)) - vx * (n_frames - 1) / 2
                        cy = float(rng.integers(200, 340)) - vy * (n_frames - 1) / 2
                        # (vx, vy) is the ball's velocity relative to the scene; while the camera
                        # pans right by `pan` px/frame the ball's on-screen position slides left with it.
                        frames = [
                            render(tex, (pan * i, 0), (cx + (vx - pan) * i, cy + vy * i), r)
                            for i in range(n_frames)
                        ]
                        res = track_objects(frames)
                        total += 1
                        truth = name
                        ok += bool(res.tracks) and res.tracks[0].direction == truth
                        wrong += bool(res.tracks) and res.tracks[0].direction != truth
                        old = analyze_motion(frames[-2], frames[-1]).hint
                        ok_old += ("目标" + name.replace("向", "向", 1)) in old.replace("主要", "") and not pan
                label = f"N={n_frames} pan={'yes' if pan else 'no '} r={r:2d}px"
                print(f"{label:22s} {ok:5d}/{total:<3d}{wrong:6d} {total - ok - wrong:7d}   {ok_old:14d}/{total}")

    tex = make_texture(rng)
    frames = [render(tex, (0, 0), (300 + 40 * i, 270), 40) for i in range(6)]
    t0 = time.perf_counter()
    for _ in range(20):
        track_objects(frames)
    print(f"track_objects on 6 frames: {(time.perf_counter() - t0) / 20 * 1000:.1f} ms")
    frames3 = frames[-3:]
    t0 = time.perf_counter()
    for _ in range(20):
        track_objects(frames3)
    print(f"track_objects on 3 frames: {(time.perf_counter() - t0) / 20 * 1000:.1f} ms")


def run_on_video(video: str, trials: int) -> None:
    from ghost_vision.continuity import extract_burst
    from ghost_vision.video import _probe_duration_sec, _resolve_ffmpeg

    rng = np.random.default_rng(4321)
    duration = _probe_duration_sec(__import__("pathlib").Path(video), _resolve_ffmpeg()) or 10.0
    print(f"real footage background: {video}")
    print(f"{'scene':22s} {'correct':>8s} {'wrong':>6s} {'missed':>7s}")
    for n_frames in (3, 6):
        for r in (12, 20, 40, 80):
            ok = wrong = total = 0
            for name, (ux, uy) in DIRS.items():
                for _ in range(trials):
                    start = float(rng.uniform(0.2, max(0.3, duration - 1.5)))
                    burst = extract_burst(video, start, n_frames, 12.0, W)
                    if len(burst) < n_frames:
                        continue
                    bw, bh = burst[0].size
                    step = float(rng.integers(max(18, r // 2), 70)) * bw / W
                    norm = (ux * ux + uy * uy) ** 0.5
                    vx, vy = ux / norm * step, uy / norm * step
                    cx = float(rng.uniform(0.35, 0.65)) * bw - vx * (n_frames - 1) / 2
                    cy = float(rng.uniform(0.38, 0.62)) * bh - vy * (n_frames - 1) / 2
                    rr = r * bw / W
                    frames = []
                    for i, im in enumerate(burst):
                        im = im.copy()
                        x, y = cx + vx * i, cy + vy * i
                        ImageDraw.Draw(im).ellipse((x - rr, y - rr, x + rr, y + rr), fill=(250, 220, 40))
                        frames.append(im)
                    res = track_objects(frames)
                    total += 1
                    # The ball is the largest coherent mover we added; accept it at any rank.
                    dirs = [t.direction for t in res.tracks]
                    ok += name in dirs
                    wrong += bool(dirs) and name not in dirs
            label = f"N={n_frames} r={r:2d}px"
            print(f"{label:22s} {ok:5d}/{total:<3d}{wrong:6d} {total - ok - wrong:7d}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--video", default=None, help="Use frames of this real clip as the background")
    args = parser.parse_args()
    if args.video:
        run_on_video(args.video, args.trials)
    else:
        run(args.trials)
