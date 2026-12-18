"""Drawn-animation motion, dissolve cuts, given cut times and per-shot sheets."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ghost_vision import (
    GhostConfig,
    TrackConfig,
    compose_trajectory,
    continuity_report,
    detect_cuts,
    shot_sheets,
    track_objects,
)
from ghost_vision.cli import main as cli_main
from ghost_vision.continuity import _given_cuts, _split_at_cut
from ghost_vision.flow import camera_steady

W, H = 640, 360
HAS_FFMPEG = shutil.which("ffmpeg") is not None


def _room(seed: int) -> Image.Image:
    """Flat-coloured background with many sharp-edged shapes, like a drawn interior."""
    rng = np.random.default_rng(seed)
    base = tuple(int(v) for v in rng.integers(30, 200, 3))
    im = Image.new("RGB", (W, H), base)
    d = ImageDraw.Draw(im)
    for _ in range(90):
        x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
        w, h = int(rng.integers(12, 60)), int(rng.integers(12, 60))
        d.rectangle((x, y, x + w, y + h), fill=tuple(int(v) for v in rng.integers(20, 235, 3)), outline=(20, 20, 20))
    return im


def _die(bg: Image.Image, x: float, y: float, angle: float, r: int = 44) -> Image.Image:
    """A spinning die: outlined square with dots."""
    s = 2 * r
    face = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(face)
    m = int(r * 0.32)
    d.rectangle((m, m, s - m, s - m), fill=(236, 214, 178, 255), outline=(40, 30, 20, 255), width=3)
    for px, py in ((0.42, 0.42), (0.58, 0.58), (0.42, 0.62), (0.62, 0.40), (0.5, 0.5)):
        d.ellipse((px * s - 5, py * s - 5, px * s + 5, py * s + 5), fill=(20, 16, 12, 255))
    face = face.rotate(angle, Image.Resampling.BICUBIC)
    im = bg.copy()
    im.paste(face, (int(x - r), int(y - r)), face)
    return im


def _write_video(path: Path, frames: list[Image.Image], fps: int = 24) -> None:
    raw = b"".join(f.tobytes() for f in frames)
    w, h = frames[0].size
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
         "-r", str(fps), "-i", "-", "-pix_fmt", "yuv420p", "-crf", "16", str(path)],
        input=raw, check=True,
    )


def _dissolve_film(shots: int = 3, shot_len: int = 36, blend: int = 2) -> tuple[list[Image.Image], list[float]]:
    """Shots with a die crossing them, joined by `blend` blended frames. Returns (frames, join times)."""
    frames: list[Image.Image] = []
    joins: list[float] = []
    for s in range(shots):
        bg = _room(50 + s)
        shot = [_die(bg, 120 + 8 * i, 180, 0) for i in range(shot_len)]
        if frames:
            joins.append(len(frames) / 24.0)
            last = frames[-1]
            frames += [Image.blend(last, shot[0], (k + 1) / (blend + 1)) for k in range(blend)]
        frames += shot
    return frames, joins


class TestAnimationTracking(unittest.TestCase):
    def test_held_poses(self) -> None:
        # Animated "on twos": the picture only changes every second frame.
        bg = _room(1)
        xs = [420, 420, 380, 380, 340, 340]
        res = track_objects([_die(bg, x, 180, 0) for x in xs])
        self.assertTrue(res.tracks)
        self.assertEqual(res.tracks[0].direction, "向左")

    def test_spinning_object(self) -> None:
        bg = _room(2)
        frames = [_die(bg, 200 + 24 * i, 180, 8 * i) for i in range(6)]
        res = track_objects(frames)
        self.assertTrue(res.tracks)
        self.assertEqual(res.tracks[0].direction, "向右")
        self.assertEqual(compose_trajectory(frames, GhostConfig(max_width=None)).mode_used, "trajectory")

    def test_start_from_rest(self) -> None:
        bg = _room(3)
        ys = [90, 90, 92, 102, 130, 180]
        res = track_objects([_die(bg, 320, y, 5 * i) for i, y in enumerate(ys)])
        self.assertTrue(res.tracks)
        self.assertEqual(res.tracks[0].direction, "向下")

    def test_turn_is_described(self) -> None:
        bg = _room(4)
        pts = [(200, 260), (220, 200), (240, 150), (270, 160), (300, 190), (330, 215)]
        res = track_objects([_die(bg, x, y, 6 * i) for i, (x, y) in enumerate(pts)])
        self.assertTrue(res.tracks)
        self.assertEqual(res.tracks[0].method, "appearance")
        self.assertTrue(any("途中转向" in n for n in res.tracks[0].notes), res.tracks[0].notes)

    def test_fallback_can_be_disabled(self) -> None:
        bg = _room(2)
        frames = [_die(bg, 200 + 24 * i, 180, 8 * i) for i in range(6)]
        res = track_objects(frames, TrackConfig(appearance_fallback=False))
        self.assertFalse(any(t.method == "appearance" for t in res.tracks))

    def test_spin_and_blink_in_place_have_no_direction(self) -> None:
        bg = _room(5)
        spin = track_objects([_die(bg, 320, 180, 20 * i) for i in range(6)])
        self.assertEqual(spin.tracks, [])
        blink = []
        for i in range(6):
            im = bg.copy()
            ImageDraw.Draw(im).rectangle((300, 150, 360, 210), fill=(250, 250, 250) if i % 2 else (10, 10, 10))
            blink.append(im)
        self.assertEqual(track_objects(blink).tracks, [])

    def test_zoom_roll_wheel_and_growth_have_no_direction(self) -> None:
        base = _room(5)

        def warp(scale: float, angle: float) -> Image.Image:
            w, h = W / scale, H / scale
            box = ((W - w) / 2, (H - h) / 2, (W + w) / 2, (H + h) / 2)
            return base.rotate(angle, Image.Resampling.BICUBIC).resize((W, H), Image.Resampling.BICUBIC, box=box)

        def wheel(angle: float) -> Image.Image:
            disc = base.crop((100, 60, 300, 260)).rotate(angle, Image.Resampling.BICUBIC)
            mask = Image.new("L", disc.size, 0)
            ImageDraw.Draw(mask).ellipse((4, 4, 196, 196), fill=255)
            im = base.copy()
            im.paste(disc, (300, 80), mask)
            return im

        def grow(i: int) -> Image.Image:
            im = base.copy()
            r = 30 + 25 * i
            d = ImageDraw.Draw(im)
            d.ellipse((320 - r, 180 - r, 320 + r, 180 + r), fill=(250, 200, 0), outline=(0, 0, 0), width=4)
            d.ellipse((320 - r // 3, 180 - r // 3, 320 + r // 3, 180 + r // 3), fill=(200, 0, 0))
            return im

        scenes = {
            "zoom": [warp(1.0 + 0.03 * i, 0) for i in range(6)],
            "roll": [warp(1.2, 2 * i) for i in range(6)],
            "wheel": [wheel(8 * i) for i in range(6)],
            "grow": [grow(i) for i in range(6)],
        }
        for name, frames in scenes.items():
            for part in (frames, frames[-3:]):
                found = [t.direction for t in track_objects(part).tracks if t.method == "appearance"]
                self.assertEqual(found, [], f"{name} with {len(part)} frames")

    def test_repeated_rows_never_run_backwards(self) -> None:
        bg = _room(5)
        frames = []
        for i in range(6):
            im = bg.copy()
            d = ImageDraw.Draw(im)
            for row in range(10):
                d.text((250, 150 + 20 * row - 12 * i), "GHOST VISION STAFF ROLL", fill=(255, 255, 255))
            frames.append(im)
        self.assertNotIn("向下", [t.direction for t in track_objects(frames).tracks])

    def test_swing_back_gets_no_direction(self) -> None:
        bg = _room(7)
        res = track_objects([_die(bg, 200 + x, 180, 0) for x in (0, 60, 120, 100, 80, 60)])
        self.assertEqual(res.tracks, [])

    def test_unusual_frame_sizes(self) -> None:
        for size in ((2560, 60), (640, 2400), (40, 24), (101, 67)):
            frames = [_die(_room(8), 200 + 20 * (i // 2), 180, 0).resize(size) for i in range(6)]
            track_objects(frames)

    def test_tracking_shot_is_not_a_steady_camera(self) -> None:
        wide = _room(9).resize((W * 2, H), Image.Resampling.NEAREST)
        subject = _room(33).resize((374, 259), Image.Resampling.NEAREST)
        frames = []
        for i in range(6):
            im = wide.crop((12 * i, 0, 12 * i + W, H)).copy()
            im.paste(subject, (133, 50))
            frames.append(im)
        self.assertFalse(camera_steady(frames))
        self.assertFalse(camera_steady(frames[:3]))

    def test_zoom_is_not_a_steady_camera(self) -> None:
        big = _room(6).resize((W * 2, H * 2), Image.Resampling.BICUBIC)
        zoom = []
        for i in range(6):
            s = 1.0 - 0.03 * i
            w, h = int(W * 2 * s), int(H * 2 * s)
            x, y = (W * 2 - w) // 2, (H * 2 - h) // 2
            zoom.append(big.crop((x, y, x + w, y + h)).resize((W, H), Image.Resampling.BICUBIC))
        self.assertFalse(camera_steady(zoom))
        res = compose_trajectory(zoom, GhostConfig(max_width=None))
        self.assertNotIn("镜头基本没动", res.hint)
        bg = _room(6)
        self.assertTrue(camera_steady([_die(bg, 200 + 30 * i, 180, 0, r=90) for i in range(6)]))


class TestSplitAtCut(unittest.TestCase):
    def test_blended_frames_are_left_out(self) -> None:
        a, b = _room(10), _room(11)
        blend = [Image.blend(a, b, k / 4) for k in (1, 2, 3)]
        burst = [a] * 12 + blend + [b] * 12
        for expected in (10, 12, 14, 17):  # the stated time may be a little off
            split = _split_at_cut(burst, expected, 5, rate=24, fps=12)
            self.assertEqual(split.blended, 3, expected)
            self.assertTrue(len(split.before) == 5 and all(f is a for f in split.before))
            self.assertTrue(len(split.after) == 5 and all(f is b for f in split.after))

    def test_long_dissolve(self) -> None:
        a, b = _room(12), _room(13)
        blend = [Image.blend(a, b, k / 11) for k in range(1, 11)]
        split = _split_at_cut([a] * 20 + blend + [b] * 20, 20, 5, rate=24, fps=12)
        self.assertGreaterEqual(split.blended, 9)
        self.assertTrue(all(f is b for f in split.after))

    def test_no_cut_at_the_given_time(self) -> None:
        a = _room(14)
        split = _split_at_cut([a] * 30, 15, 5, rate=24, fps=12)
        self.assertLess(split.jump, 0.06)
        self.assertEqual((len(split.before), len(split.after)), (5, 5))

    def test_given_times_are_cleaned(self) -> None:
        self.assertEqual(_given_cuts([9.8, 0.0, 3.9, 3.9, 20.0], 20.0), [3.9, 9.8])
        for bad in ([], [0.0], [-1.0, 3.0], [float("nan")]):
            with self.assertRaises(ValueError):
                _given_cuts(bad, 20.0)


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg not installed")
class TestDissolveVideo(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls._tmp.name)
        frames, cls.joins = _dissolve_film()
        cls.video = cls.dir / "film.mp4"
        _write_video(cls.video, frames)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_short_dissolves_are_detected(self) -> None:
        cuts = detect_cuts(self.video)
        self.assertEqual(len(cuts), len(self.joins))
        for cut, join in zip(cuts, self.joins):
            self.assertLess(abs(cut - join), 0.2)

    def test_given_cut_times_ignore_max_cuts(self) -> None:
        report = continuity_report(
            self.video, self.dir / "given", max_cuts=1, cut_times=[0.0, *self.joins], sheet=True
        )
        self.assertEqual(report.cut_count, 2)
        self.assertEqual([c["verdict"] for c in report.cuts], ["consistent", "consistent"])
        self.assertTrue(all(c["cut_found"] for c in report.cuts))
        self.assertEqual(len(report.sheet_paths), 1)
        self.assertNotIn("before", report.summary()["cuts"][0])

    def test_light_changes_and_tiny_shots(self) -> None:
        base, other = _room(70), _room(71)
        dim = [Image.eval(base, lambda v, k=k: int(v * (1 - 0.13 * k))) for k in range(1, 6)]
        ramp = self.dir / "ramp.mp4"
        _write_video(ramp, [base] * 30 + dim + [dim[-1]] * 30)
        self.assertEqual(detect_cuts(ramp), [])

        tiny = self.dir / "tiny.mp4"
        _write_video(tiny, [base] * 30 + [other] * 5 + [base] * 30)
        res = shot_sheets(tiny, self.dir / "tiny", cut_times=[30 / 24, 35 / 24])
        shot = res.shots[1]
        self.assertEqual([t["mode_used"] for t in shot["tiles"]], ["single"])
        with Image.open(shot["path"]) as im:
            tile = np.asarray(im.convert("RGB").crop((0, im.height - 100, im.width, im.height)).resize((32, 8)), float)
        truth = [np.asarray(f.crop((0, 300, W, H)).resize((32, 8)), float) for f in (base, other)]
        self.assertLess(np.abs(tile - truth[1]).mean(), np.abs(tile - truth[0]).mean())

    def test_wrong_time_is_reported_as_such(self) -> None:
        report = continuity_report(self.video, self.dir / "wrong", cut_times=[0.75])
        self.assertFalse(report.cuts[0]["cut_found"])
        self.assertEqual(report.cuts[0]["verdict"], "no_cut")
        self.assertIn("没有发现画面切换", report.cuts[0]["hint"])

    def test_one_sheet_per_shot(self) -> None:
        res = shot_sheets(self.video, self.dir / "sheets", rows=2, cols=2, sheet_size=800)
        self.assertEqual(len(res.output_paths), 3)
        short = res.summary()["shots"]
        self.assertEqual([s["path"] for s in short], res.output_paths)
        self.assertTrue(all("tiles" not in s for s in short))
        self.assertTrue(any("向右" in line for line in short[0]["motion"]))
        for shot in res.shots:
            times = [t["time_sec"] for t in shot["tiles"]]
            self.assertEqual(times, sorted(times))
            self.assertTrue(all(shot["start_sec"] <= t <= shot["end_sec"] for t in times))
            with Image.open(shot["path"]) as im:
                self.assertLessEqual(max(im.size), 800)

    def test_cli(self) -> None:
        times = ",".join(str(round(t, 3)) for t in self.joins)
        out = self.dir / "cli"
        self.assertEqual(cli_main(["sheets", str(self.video), "-o", str(out), "--cut-times", times]), 0)
        self.assertEqual(json.loads((out / "shot_sheets.json").read_text(encoding="utf-8"))["shot_count"], 3)
        self.assertEqual(
            cli_main(["continuity", str(self.video), "-o", str(out), "--cut-times", times, "--sheet"]), 0
        )
        self.assertTrue((out / "cuts_sheet_01.jpg").is_file())


if __name__ == "__main__":
    unittest.main()
