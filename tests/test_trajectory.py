"""Tests for object tracking, trajectory compositing and cut continuity (v0.3.0)."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ghost_vision import (
    GhostConfig,
    compare_cut,
    compose_ghost_result,
    compose_trajectory,
    continuity_report,
    track_objects,
)
from ghost_vision.cli import main as cli_main
from ghost_vision.continuity import _split_at_cut
from ghost_vision.mcp_server import _format_for
from ghost_vision.trajectory import _compose_grid

W, H = 640, 360
YELLOW = (250, 220, 40)


def _texture(seed: int, margin: int = 240) -> Image.Image:
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, ((H + margin) // 8, (W + margin) // 8, 3)).astype(np.uint8)
    return Image.fromarray(small).resize((W + margin, H + margin), Image.Resampling.BICUBIC)


def _frame(tex: Image.Image, ball=None, cam=(0, 0), r: int = 26, color=YELLOW) -> Image.Image:
    im = tex.crop((120 + cam[0], 120 + cam[1], 120 + cam[0] + W, 120 + cam[1] + H))
    if ball is not None:
        x, y = ball
        ImageDraw.Draw(im).ellipse((x - r, y - r, x + r, y + r), fill=color)
    return im


def _moving(tex: Image.Image, xs, ys=None, **kw) -> list[Image.Image]:
    ys = ys if ys is not None else [180] * len(xs)
    return [_frame(tex, (x, y), **kw) for x, y in zip(xs, ys)]


class TestTrackObjects(unittest.TestCase):
    def test_eight_directions_on_three_and_six_frames(self) -> None:
        tex = _texture(1)
        cases = {
            "向右": (1, 0), "向右上": (1, -1), "向上": (0, -1), "向左上": (-1, -1),
            "向左": (-1, 0), "向左下": (-1, 1), "向下": (0, 1), "向右下": (1, 1),
        }
        for n in (3, 6):
            for name, (ux, uy) in cases.items():
                step = 26
                xs = [320 + ux * step * (i - (n - 1) / 2) for i in range(n)]
                ys = [180 + uy * step * (i - (n - 1) / 2) for i in range(n)]
                res = track_objects(_moving(tex, xs, ys))
                self.assertEqual(len(res.tracks), 1, f"{name} n={n}: {res.hint}")
                self.assertEqual(res.tracks[0].direction, name, f"n={n}")
                self.assertIn(name, res.hint)

    def test_reconstructed_path_matches_true_positions(self) -> None:
        tex = _texture(2)
        xs = [120, 200, 264, 312, 344, 360]  # decelerating
        res = track_objects(_moving(tex, xs))
        track = res.tracks[0]
        self.assertEqual(track.speed_trend, "减速")
        got = [x / 100.0 * W for x, _ in track.points_pct]
        for truth, value in zip(xs, got):
            self.assertLess(abs(truth - value), 10.0)

    def test_object_that_stops_is_reported_as_stopped(self) -> None:
        tex = _texture(3)
        res = track_objects(_moving(tex, [150, 210, 270, 330, 330, 330]))
        self.assertEqual(len(res.tracks), 1)
        track = res.tracks[0]
        self.assertEqual(track.direction, "向右")
        self.assertFalse(track.moving_at_end)
        self.assertTrue(any("停住" in note for note in track.notes))

    def test_stutter_frame_is_flagged(self) -> None:
        tex = _texture(4)
        res = track_objects(_moving(tex, [150, 200, 250, 250, 300, 350, 400]))
        self.assertEqual(len(res.tracks), 1)
        self.assertTrue(any("卡顿" in note for note in res.tracks[0].notes), res.tracks[0].notes)

    def test_static_scene_and_flicker_report_no_track(self) -> None:
        tex = _texture(5)
        still = [_frame(tex, (300, 180)) for _ in range(4)]
        self.assertEqual(track_objects(still).tracks, [])

        # A lamp that blinks in place and sensor-like noise must not become a "moving object".
        rng = np.random.default_rng(0)
        frames = []
        for i in range(6):
            im = _frame(tex, (300, 180), color=YELLOW if i % 2 else (40, 60, 250))
            arr = np.asarray(im, dtype=np.int16) + rng.integers(-6, 7, (H, W, 3))
            frames.append(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)))
        self.assertEqual(track_objects(frames).tracks, [])

    def test_object_appearing_and_staying_has_no_direction(self) -> None:
        tex = _texture(6)
        frames = [_frame(tex), _frame(tex, (300, 180)), _frame(tex, (300, 180))]
        self.assertEqual(track_objects(frames).tracks, [])

    def test_two_frames_cannot_give_direction(self) -> None:
        tex = _texture(7)
        res = track_objects(_moving(tex, [200, 260]))
        self.assertEqual(res.tracks, [])
        self.assertTrue(res.skipped_reason)

    def test_distance_and_path_use_the_same_unit(self) -> None:
        tex = _texture(50)
        n = 6
        res = track_objects(_moving(tex, [320] * n, [60 + 44 * i for i in range(n)]))
        track = res.tracks[0]
        self.assertEqual(track.direction, "向下")
        self.assertGreaterEqual(track.path_pct + 1e-6, track.distance_pct)
        # 220 px of vertical travel on a 640 px wide frame is ~34% of the frame width.
        self.assertAlmostEqual(track.distance_pct, 220 / W * 100.0, delta=4.0)
        self.assertIn(f"{track.distance_pct:.0f}% 画面宽度", res.hint)

    def test_two_objects_tracked_separately(self) -> None:
        tex = _texture(8)
        frames = []
        for i in range(6):
            im = _frame(tex, (140 + 40 * i, 110))
            ImageDraw.Draw(im).ellipse((500 - 36 * i - 22, 250 - 22, 500 - 36 * i + 22, 250 + 22), fill=(60, 200, 250))
            frames.append(im)
        res = track_objects(frames)
        self.assertEqual(sorted(t.direction for t in res.tracks), ["向右", "向左"])

    def test_camera_pan_is_removed_before_tracking(self) -> None:
        tex = _texture(9)
        # Camera pans right 10 px/frame; relative to the scene the ball moves right 26 px/frame.
        frames = [_frame(tex, (200 + 16 * i, 180), cam=(10 * i, 0)) for i in range(6)]
        res = track_objects(frames)
        self.assertIsNotNone(res.camera)
        self.assertIn("视角右转", res.camera["hint"])
        self.assertEqual(len(res.tracks), 1)
        self.assertEqual(res.tracks[0].direction, "向右")

        # Pure pan, nothing else moving: camera reported, no object invented.
        pure = [_frame(tex, cam=(12 * i, 0)) for i in range(5)]
        res = track_objects(pure)
        self.assertIsNotNone(res.camera)
        self.assertEqual(res.tracks, [])


def _skyline(margin: int = 240) -> Image.Image:
    """Mostly flat scenery: plain sky and ground with a few buildings, like a real wide shot."""
    w, h = W + margin, H + margin
    im = Image.new("RGB", (w, h), (150, 185, 230))
    d = ImageDraw.Draw(im)
    ground = int(h * 0.7)
    d.rectangle((0, ground, w, h), fill=(90, 140, 95))
    for k, x in enumerate(range(20, w, 150)):
        top = ground - 80 - (k * 53) % 150
        d.rectangle((x, top, x + 70, ground), fill=(70, 80, 110))
        for wy in range(top + 12, ground - 10, 24):
            d.rectangle((x + 10, wy, x + 24, wy + 10), fill=(240, 220, 150))
            d.rectangle((x + 44, wy, x + 58, wy + 10), fill=(240, 220, 150))
    return im


class TestSparsePan(unittest.TestCase):
    """A pan over flat scenery changes few pixels; it must not be read as moving objects."""

    def test_pan_over_flat_scenery_is_camera_not_objects(self) -> None:
        sky = _skyline()
        for (cx, cy), word in (((18, 0), "向左"), ((-18, 0), "向右"), ((0, 18), "向上"), ((0, -18), "向下")):
            frames = [_frame(sky, cam=(cx * i, cy * i)) for i in range(3)]
            res = track_objects(frames)
            self.assertEqual(res.tracks, [], f"pan {word} reported objects: {res.hint}")
            self.assertIsNotNone(res.camera, f"pan {word} not recognised")
            self.assertIn(word, res.camera["hint"])
            self.assertIn(f"画面整体{word}平移", compose_ghost_result(frames, GhostConfig()).motion.hint)

    def test_single_object_on_flat_background_stays_an_object(self) -> None:
        plain = Image.new("RGB", (W + 240, H + 240), (150, 185, 230))
        for r in (14, 40, 70):
            res = track_objects(_moving(plain, [200, 250, 300], r=r))
            self.assertIsNone(res.camera, f"r={r}: object mistaken for a pan")
            self.assertEqual([t.direction for t in res.tracks], ["向右"], f"r={r}: {res.hint}")

    def test_object_in_front_of_static_flat_scenery(self) -> None:
        sky = _skyline()
        res = track_objects(_moving(sky, [200, 250, 300], ys=[90, 90, 90]))
        self.assertIsNone(res.camera)
        self.assertEqual([t.direction for t in res.tracks], ["向右"])

    def test_object_moving_against_a_pan_over_flat_scenery(self) -> None:
        sky = _skyline()
        # Camera pans right 18 px/frame (scenery slides left); the ball moves right across the sky.
        frames = [_frame(sky, (220 + 40 * i, 80), cam=(18 * i, 0)) for i in range(4)]
        res = track_objects(frames)
        self.assertIsNotNone(res.camera)
        self.assertIn("向左", res.camera["hint"])
        self.assertTrue(all(t.direction == "向右" for t in res.tracks), res.hint)


class TestComposeTrajectory(unittest.TestCase):
    def test_current_subject_untouched_and_ghosts_visible(self) -> None:
        tex = _texture(10)
        xs = [120, 190, 260, 330, 400, 470]
        frames = _moving(tex, xs)
        res = compose_trajectory(frames, GhostConfig(max_width=None), annotate=False)
        self.assertEqual(res.mode_used, "trajectory")
        out = np.asarray(res.image).astype(int)
        newest = np.asarray(frames[-1]).astype(int)

        yy, xx = np.mgrid[0:H, 0:W]
        subject = (xx - xs[-1]) ** 2 + (yy - 180) ** 2 < 22 ** 2
        self.assertLess(np.abs(out - newest)[subject].max(), 12)

        # The oldest and the previous positions show a yellow-ish ghost over the texture.
        for x in (xs[0], xs[-2] - 18):
            spot = (xx - x) ** 2 + (yy - 180) ** 2 < 8 ** 2
            self.assertGreater(np.abs(out - newest)[spot].mean(), 12)
        # Far away from the path nothing changes.
        self.assertEqual(int(np.abs(out - newest)[300:, :].max()), 0)

    def test_annotation_draws_on_image_and_metadata_is_serialisable(self) -> None:
        import json

        tex = _texture(11)
        frames = _moving(tex, [120, 190, 260, 330, 400])
        plain = compose_trajectory(frames, GhostConfig(max_width=None), annotate=False)
        marked = compose_trajectory(frames, GhostConfig(max_width=None), annotate=True)
        self.assertGreater(int(np.abs(np.asarray(plain.image).astype(int) - np.asarray(marked.image).astype(int)).sum()), 0)
        data = json.loads(json.dumps(marked.to_dict(), ensure_ascii=False))
        self.assertEqual(data["tracks"][0]["direction"], "向右")
        self.assertEqual(data["tracks"][0]["frames"], [1, 2, 3, 4, 5])

    def test_fallback_hint_never_contradicts_empty_tracks(self) -> None:
        # Whole frame is noise plus a big block: the tracker abstains on the burst, so the
        # hint must not name numbered objects that the `tracks` list does not contain.
        rng = np.random.default_rng(9)
        frames = []
        for i in range(8):
            im = Image.fromarray(rng.integers(0, 255, (H, W, 3)).astype(np.uint8))
            ImageDraw.Draw(im).rectangle((40 + 64 * i, 100, 200 + 64 * i, 260), fill=(230, 30, 30))
            frames.append(im)
        res = compose_trajectory(frames, GhostConfig(max_width=None))
        self.assertEqual(res.tracking.tracks, [])
        self.assertNotIn("目标①", res.hint)

    def test_falls_back_to_ghost_when_nothing_trackable(self) -> None:
        tex = _texture(12)
        res = compose_trajectory([_frame(tex, (300, 180))] * 4, GhostConfig(max_width=None))
        self.assertTrue(res.mode_used.startswith("fallback_"))
        self.assertEqual(res.image.size, (W, H))


def _zoom(tex: Image.Image, per_step: float, n: int = 6) -> list[Image.Image]:
    """Push-in (per_step > 0) or pull-out (< 0) on the centre of the texture."""
    cx, cy = tex.width / 2, tex.height / 2
    out = []
    for i in range(n):
        k = (1.0 + abs(per_step)) ** (i if per_step > 0 else n - 1 - i)
        box = (cx - W / 2 / k, cy - H / 2 / k, cx + W / 2 / k, cy + H / 2 / k)
        out.append(tex.resize((W, H), Image.Resampling.BICUBIC, box=box))
    return out


class TestWideChange(unittest.TestCase):
    """Zooms change the whole frame a little: never call that a small local target."""

    def test_zoom_hint_abstains_and_frames_are_tiled(self) -> None:
        tex = _texture(50)
        for per_step in (0.01, -0.01, 0.03, -0.03):
            with self.subTest(per_step=per_step):
                frames = _zoom(tex, per_step)
                ghost = compose_ghost_result(frames[-3:], GhostConfig(max_width=None))
                self.assertEqual(ghost.mode_used, "strip_1x3")
                self.assertFalse(ghost.scene_cut)
                self.assertTrue(ghost.motion.wide_change)
                traj = compose_trajectory(frames, GhostConfig(max_width=None))
                self.assertEqual(traj.mode_used, "fallback_grid")
                for hint in (ghost.motion.hint, traj.hint):
                    self.assertNotIn("局部小目标", hint)
                    self.assertNotIn("区域静止", hint)
                    self.assertIn("镜头推拉", hint)

    def test_grid_tiles_are_the_frames_in_order_within_max_width(self) -> None:
        shades = [Image.new("RGB", (W, H), (v, v, v)) for v in (10, 50, 90, 130, 170, 210)]
        grid = _compose_grid(shades, 960)
        self.assertLessEqual(grid.width, 960)
        tw, th = grid.width // 3, grid.height // 2
        seen = [grid.getpixel((c * tw + tw // 2, r * th + th // 2))[0] for r in (0, 1) for c in (0, 1, 2)]
        self.assertEqual(seen, [10, 50, 90, 130, 170, 210])

    def test_local_mover_pan_and_static_keep_their_modes(self) -> None:
        tex = _texture(51)
        mover = _moving(tex, [150 + 40 * i for i in range(6)])
        self.assertEqual(compose_ghost_result(mover[-3:], GhostConfig(max_width=None)).mode_used, "ghost_diff")
        self.assertEqual(compose_trajectory(mover, GhostConfig(max_width=None)).mode_used, "trajectory")
        pan = [_frame(tex, cam=(12 * i, 0)) for i in range(6)]
        res = compose_ghost_result(pan[-3:], GhostConfig(max_width=None))
        self.assertEqual(res.mode_used, "ghost_diff")
        self.assertIn("向左", res.motion.hint)
        self.assertNotEqual(compose_trajectory(pan, GhostConfig(max_width=None)).mode_used, "fallback_grid")

    def test_large_tracked_subject_is_not_a_wide_change(self) -> None:
        tex = _texture(52)
        frames = _moving(tex, [230, 320, 410], r=110)
        res = compose_ghost_result(frames, GhostConfig(max_width=None))
        self.assertEqual(res.mode_used, "ghost_diff")
        self.assertIn("目标①", res.motion.hint)
        self.assertNotIn("镜头推拉", res.motion.hint)

    def test_fades_and_flashes_are_light_changes_not_zooms(self) -> None:
        base = np.asarray(_frame(_texture(54)), dtype=np.float32)
        fade = [Image.fromarray((base * (1 - 0.1 * i)).astype(np.uint8)) for i in range(6)]
        flash = [Image.fromarray(np.clip(base * 0.7 + (40 if i else 0), 0, 255).astype(np.uint8)) for i in range(3)]
        for res in (
            compose_ghost_result(fade[-3:], GhostConfig(max_width=None)),
            compose_ghost_result(flash, GhostConfig(max_width=None)),
        ):
            self.assertNotEqual(res.mode_used, "strip_1x3")
            self.assertNotIn("镜头推拉", res.motion.hint)
            self.assertNotIn("局部小目标", res.motion.hint)
        traj = compose_trajectory(fade, GhostConfig(max_width=None))
        self.assertNotEqual(traj.mode_used, "fallback_grid")
        self.assertIn("明暗", traj.hint)

    def test_cut_inside_a_burst_is_named_as_a_cut(self) -> None:
        a, b = _frame(_texture(55)), _frame(_texture(56))
        for k in (2, 3, 4):
            res = compose_trajectory([a] * k + [b] * (6 - k), GhostConfig(max_width=None))
            self.assertEqual(res.mode_used, "fallback_grid")
            self.assertIn(f"第 {k} 帧与第 {k + 1} 帧之间画面突变", res.hint)
            self.assertNotIn("镜头推拉", res.hint)

    def test_off_centre_zoom_is_not_reported_as_a_pan(self) -> None:
        tex = _texture(57)
        frames = []
        for i in range(6):
            k = 1.03**i
            box = (300 - 200 / k, 250 - 150 / k, 300 - 200 / k + W / k, 250 - 150 / k + H / k)
            frames.append(tex.resize((W, H), Image.Resampling.BICUBIC, box=box))
        res = compose_ghost_result(frames[-3:], GhostConfig(max_width=None))
        self.assertNotIn("视角", res.motion.hint)
        self.assertEqual(res.mode_used, "strip_1x3")
        self.assertEqual(compose_trajectory(frames, GhostConfig(max_width=None)).mode_used, "fallback_grid")

    def test_tiling_can_be_switched_off_and_cut_tiles_never_contain_a_grid(self) -> None:
        frames = _zoom(_texture(53), 0.03)
        off = GhostConfig(max_width=None, tile_on_wide_change=False)
        self.assertEqual(compose_ghost_result(frames[-3:], off).mode_used, "ghost_diff")
        self.assertEqual(compose_trajectory(frames, off).mode_used, "fallback_ghost_diff")
        cut = compare_cut(frames, frames)
        self.assertEqual(cut.before.mode_used, "fallback_ghost_diff")


class TestCutContinuity(unittest.TestCase):
    def _shot(self, seed: int, xs) -> list[Image.Image]:
        return _moving(_texture(seed), xs)

    def test_verdicts(self) -> None:
        right = [150 + 30 * i for i in range(5)]
        left = [480 - 30 * i for i in range(5)]
        still = [320] * 5

        same = compare_cut(self._shot(20, right), self._shot(21, right))
        self.assertEqual(same.verdict, "consistent")

        flipped = compare_cut(self._shot(22, right), self._shot(23, left))
        self.assertEqual(flipped.verdict, "reversed")
        self.assertIn("越轴", flipped.hint)

        cut_off = compare_cut(self._shot(24, right), self._shot(25, still))
        self.assertEqual(cut_off.verdict, "motion_stops")

        fast = [100 + 75 * i for i in range(5)]
        jump = compare_cut(self._shot(26, right), self._shot(27, fast))
        self.assertEqual(jump.verdict, "consistent")
        self.assertIn("速度突变", jump.hint)
        self.assertGreater(jump.details["speed_ratio"], 2.0)

        # Side-by-side image: two tiles next to each other.
        self.assertGreater(same.image.width / same.image.height, 3.0)

    def test_too_few_frames_is_an_error_not_a_verdict(self) -> None:
        shot = self._shot(29, [150 + 30 * i for i in range(5)])
        with self.assertRaises(ValueError):
            compare_cut(shot[:2], shot)

    def test_split_picks_the_expected_cut_and_stays_inside_one_shot(self) -> None:
        a, b, c = _frame(_texture(60)), _frame(_texture(61)), _frame(_texture(62))
        # Shot A (6 frames), a very short shot B (3 frames), then shot C (5 frames).
        burst = [a] * 6 + [b] * 3 + [c] * 5
        split = _split_at_cut(burst, expected_index=6, frames_per_side=5)
        before, after = split.before, split.after
        self.assertGreater(split.jump, 0.06)
        self.assertEqual(len(before), 5)
        self.assertTrue(all(f is a for f in before))
        self.assertEqual(len(after), 3)
        self.assertTrue(all(f is b for f in after))
        # Asking about the second cut gives B | C, with B not reaching back into A.
        split = _split_at_cut(burst, expected_index=9, frames_per_side=5)
        before, after = split.before, split.after
        self.assertTrue(all(f is b for f in before) and len(before) == 3)
        self.assertTrue(all(f is c for f in after) and len(after) == 5)

    def test_busy_untrackable_footage_is_unclear_not_still(self) -> None:
        rng = np.random.default_rng(3)
        noise = [Image.fromarray(rng.integers(0, 255, (H, W, 3)).astype(np.uint8)) for _ in range(4)]
        res = compare_cut(noise, self._shot(28, [150 + 30 * i for i in range(5)]))
        self.assertEqual(res.verdict, "unclear")

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
    def test_report_on_video_with_cuts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            shots = [
                self._shot(30, [100 + 14 * i for i in range(30)]),
                self._shot(31, [120 + 14 * i for i in range(30)]),
                self._shot(32, [540 - 14 * i for i in range(30)]),
            ]
            k = 0
            for shot in shots:
                for im in shot:
                    im.save(tmp_path / f"f_{k:04d}.png")
                    k += 1
            video = tmp_path / "cuts.mp4"
            subprocess.run(
                ["ffmpeg", "-loglevel", "error", "-y", "-framerate", "24", "-i", str(tmp_path / "f_%04d.png"),
                 "-pix_fmt", "yuv420p", "-crf", "18", str(video)],
                check=True,
            )
            report = continuity_report(video, tmp_path / "out", frames_per_side=5, fps=12)
            self.assertEqual(report.cut_count, 2)
            self.assertEqual([c["verdict"] for c in report.cuts], ["consistent", "reversed"])
            for path in report.output_paths:
                self.assertTrue(Path(path).is_file())

            self.assertEqual(cli_main(["continuity", str(video), "-o", str(tmp_path / "cli_out")]), 0)
            self.assertTrue((tmp_path / "cli_out" / "continuity_report.json").is_file())

            # A burst that starts beyond the end of the video is a clean error, not a traceback.
            code = cli_main(["trajectory", "--video", str(video), "--at", "99", "-o", str(tmp_path / "x.png")])
            self.assertEqual(code, 2)


class TestCoreIntegration(unittest.TestCase):
    def test_three_frame_hint_names_object_direction(self) -> None:
        tex = _texture(40)
        res = compose_ghost_result(_moving(tex, [380, 320, 260]), GhostConfig(max_width=None))
        self.assertEqual(res.mode_used, "ghost_diff")
        self.assertIn("向左移动", res.motion.hint)
        self.assertEqual(res.motion.objects[0]["direction"], "向左")

        off = compose_ghost_result(_moving(tex, [380, 320, 260]), GhostConfig(max_width=None, object_hint=False))
        self.assertEqual(off.motion.objects, [])

    def test_low_contrast_mover_still_gets_a_trail(self) -> None:
        # Flat grey background (90) with a slightly lighter ball (116): contrast 0.10 sits
        # between the router's local threshold and the painter's 0.11 threshold.
        def flat(x: int) -> Image.Image:
            im = Image.new("RGB", (W, H), (90, 90, 90))
            ImageDraw.Draw(im).ellipse((x - 40, 140, x + 40, 220), fill=(116, 116, 116))
            return im

        frames = [flat(200), flat(300), flat(400)]
        res = compose_ghost_result(frames, GhostConfig(max_width=None))
        self.assertEqual(res.mode_used, "ghost_diff")
        out = np.asarray(res.image).astype(int)
        newest = np.asarray(frames[-1]).astype(int)
        self.assertGreater(int(np.abs(out - newest)[170:190, 290:310].max()), 3)

    def test_cut_between_older_frames_does_not_smear_previous_scene(self) -> None:
        other_scene = _frame(_texture(41))
        tex = _texture(42)
        frames = [other_scene, _frame(tex, (300, 180)), _frame(tex, (304, 180))]
        res = compose_ghost_result(frames, GhostConfig(max_width=None, adaptive=False))
        out = np.asarray(res.image).astype(int)
        newest = np.asarray(frames[-1]).astype(int)
        # Away from the ball the new scene must be untouched by the old one.
        self.assertEqual(int(np.abs(out - newest)[:80].max()), 0)

    def test_mcp_output_format_follows_suffix(self) -> None:
        self.assertEqual(_format_for(Path("a.png")), ("PNG", "image/png"))
        self.assertEqual(_format_for(Path("a.webp")), ("WEBP", "image/webp"))
        self.assertEqual(_format_for(Path("a.jpg")), ("JPEG", "image/jpeg"))
        with self.assertRaises(ValueError):
            _format_for(Path("a.bmp"))

    def test_object_slowing_down_keeps_its_history(self) -> None:
        # A big step followed by a small one is one object braking, not a cut: the oldest
        # frame must stay in the composite (its ghost is visible at the first position).
        def block(x: int) -> Image.Image:
            im = Image.new("RGB", (320, 180), (30, 30, 36))
            ImageDraw.Draw(im).rectangle((x, 50, x + 80, 130), fill=(240, 240, 240))
            return im

        frames = [block(10), block(130), block(140)]
        res = compose_ghost_result(frames, GhostConfig(max_width=None, adaptive=False))
        out = np.asarray(res.image).astype(int)
        self.assertGreater(int(out[90, 40, 0]), 60)

    def test_cli_trajectory_from_images(self) -> None:
        tex = _texture(43)
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for i, im in enumerate(_moving(tex, [150, 210, 270, 330])):
                path = Path(tmp) / f"f{i}.png"
                im.save(path)
                paths.append(str(path))
            out = Path(tmp) / "traj.png"
            self.assertEqual(cli_main(["trajectory", *paths, "-o", str(out), "--format", "PNG"]), 0)
            with Image.open(out) as im:
                self.assertEqual(im.format, "PNG")


if __name__ == "__main__":
    unittest.main()
