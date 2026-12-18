"""VLM evaluation: does the encoded image (and the text hint) actually help a vision model?

Synthetic scenes with known answers are shown to a vision model in several input forms
(single frame, raw frames, strip, ghost image, trajectory image, with / without the text
hint) and the model's multiple-choice answer is scored. Prompt tokens are taken from the
API's own usage report, so the cost of every input form is measured, not estimated.

Usage:
    OPENAI_API_KEY=... python benchmarks/vlm_eval.py --provider openai --model gpt-4.1-mini --out results.jsonl
    GEMINI_API_KEY=... python benchmarks/vlm_eval.py --provider gemini --model <model> --out results.jsonl
    python benchmarks/vlm_eval.py --summarize results.jsonl

A local or third-party OpenAI-compatible gateway works too: add --base-url http://host:port/v1
(the key is still read from the provider's environment variable).

Results are appended to the JSONL file and finished (model, scene, condition) triples are
skipped on a re-run, so an interrupted run can simply be started again.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ghost_vision import (
    TRAJECTORY_PROMPT_ZH,
    VLM_SYSTEM_PROMPT_ZH,
    GhostConfig,
    compare_cut,
    compose_ghost_result,
    compose_trajectory,
)

W, H = 960, 540
MARGIN = 400
DIRS = {
    "向右": (1, 0), "向右下": (1, 1), "向下": (0, 1), "向左下": (-1, 1),
    "向左": (-1, 0), "向左上": (-1, -1), "向上": (0, -1), "向右上": (1, -1),
}
DIR_ORDER = list(DIRS)
BALL_COLOURS = [(245, 120, 40), (250, 220, 40), (230, 60, 70), (60, 200, 120), (240, 240, 240)]


def _strip_brand(text: str) -> str:
    # The product name is removed so the result does not depend on the model recognising it.
    return re.sub(r"Ghost Vision\s*", "", text)


GHOST_PROMPT = _strip_brand(VLM_SYSTEM_PROMPT_ZH)
TRAJ_PROMPT = _strip_brand(TRAJECTORY_PROMPT_ZH)


# --------------------------------------------------------------------------- scenes


def texture_bg(rng: np.random.Generator) -> Image.Image:
    small = rng.integers(40, 215, ((H + MARGIN) // 8, (W + MARGIN) // 8, 3)).astype(np.uint8)
    return Image.fromarray(small).resize((W + MARGIN, H + MARGIN), Image.Resampling.BICUBIC)


def city_bg(rng: np.random.Generator) -> Image.Image:
    w, h = W + MARGIN, H + MARGIN
    skies = [((120, 170, 230), (215, 230, 245)), ((60, 50, 110), (240, 150, 110)), ((150, 160, 175), (210, 215, 220))]
    top, bot = skies[int(rng.integers(len(skies)))]
    yy = np.linspace(0, 1, h)[:, None, None]
    arr = np.repeat(np.array(top, np.float32) + (np.array(bot, np.float32) - np.array(top, np.float32)) * yy, w, axis=1)
    im = Image.fromarray(arr.astype(np.uint8))
    d = ImageDraw.Draw(im)
    ground = int(h * 0.72)
    d.rectangle((0, ground, w, h), fill=tuple(int(v) for v in rng.integers(70, 150, 3)))
    x = int(rng.integers(0, 60))
    while x < w:
        bw = int(rng.integers(60, 110))
        bh = int(rng.integers(90, 330))
        shade = int(rng.integers(55, 120))
        d.rectangle((x, ground - bh, x + bw, ground), fill=(shade, shade + 10, shade + 35))
        for wy in range(ground - bh + 14, ground - 12, 26):
            for wx in range(x + 10, x + bw - 16, 24):
                d.rectangle((wx, wy, wx + 12, wy + 12), fill=(240, 220, 150))
        x += bw + int(rng.integers(30, 120))
    for _ in range(40):
        sx, sy = int(rng.integers(0, w)), int(rng.integers(ground + 10, h - 4))
        d.ellipse((sx, sy, sx + 9, sy + 5), fill=tuple(int(v) for v in rng.integers(40, 110, 3)))
    return im


def render(bg: Image.Image, cam: tuple[float, float], ball, rng: np.random.Generator) -> Image.Image:
    cx0, cy0 = int(round(MARGIN / 2 + cam[0])), int(round(MARGIN / 2 + cam[1]))
    im = bg.crop((cx0, cy0, cx0 + W, cy0 + H))
    if ball is not None:
        x, y, r, colour = ball
        d = ImageDraw.Draw(im)
        d.ellipse((x - r, y - r, x + r, y + r), fill=colour)
        d.ellipse((x - r * 0.45, y - r * 0.55, x - r * 0.05, y - r * 0.15), fill=tuple(min(255, c + 70) for c in colour))
    arr = np.asarray(im, np.float32) + rng.normal(0.0, 1.5, (H, W, 3))  # sensor noise: frames never identical
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _path(n: int, unit: tuple[int, int], steps: list[float], rng: np.random.Generator) -> list[tuple[float, float]]:
    norm = (unit[0] ** 2 + unit[1] ** 2) ** 0.5
    ux, uy = unit[0] / norm, unit[1] / norm
    total = sum(steps)
    cx = float(rng.integers(380, 580)) - ux * total / 2
    cy = float(rng.integers(220, 320)) - uy * total / 2
    pts = [(cx, cy)]
    for s in steps[: n - 1]:
        pts.append((pts[-1][0] + ux * s, pts[-1][1] + uy * s))
    return pts


def build_scenes(seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    scenes: list[dict] = []
    backgrounds = (texture_bg, city_bg)

    # Task "direction": one ball, 3 frames, steady camera. 8 directions x 3 variants + 6 static controls.
    variants = [(16, 34.0), (28, 52.0), (44, 70.0)]
    for name in DIR_ORDER:
        for k, (r, step) in enumerate(variants):
            bg = backgrounds[(DIR_ORDER.index(name) + k) % 2](rng)
            colour = BALL_COLOURS[int(rng.integers(len(BALL_COLOURS)))]
            pts = _path(3, DIRS[name], [step, step], rng)
            frames = [render(bg, (0, 0), (x, y, r, colour), rng) for x, y in pts]
            scenes.append({"id": f"dir-{name}-{k}", "task": "direction", "truth": name, "frames": frames})
    for k in range(6):
        bg = backgrounds[k % 2](rng)
        colour = BALL_COLOURS[k % len(BALL_COLOURS)]
        x, y = float(rng.integers(250, 710)), float(rng.integers(160, 380))
        frames = [render(bg, (0, 0), (x, y, variants[k % 3][0], colour), rng) for _ in range(3)]
        scenes.append({"id": f"dir-static-{k}", "task": "direction", "truth": "静止", "frames": frames})

    # Task "pan": no independent object, the whole picture shifts. Truth = direction the content moves.
    for k, name in enumerate(["向右", "向左", "向上", "向下"] * 2):
        bg = backgrounds[(k // 4 + k) % 2](rng)
        ux, uy = DIRS[name]
        step = 26.0 if k < 4 else 40.0
        frames = [render(bg, (-ux * step * i, -uy * step * i), None, rng) for i in range(3)]
        scenes.append({"id": f"pan-{name}-{k // 4}", "task": "pan", "truth": name, "frames": frames})

    # Task "speed": 6 frames, is the ball speeding up, slowing down or steady?
    profiles = {"加速": [18.0, 34.0, 50.0, 66.0, 82.0], "减速": [82.0, 66.0, 50.0, 34.0, 18.0], "匀速": [50.0] * 5}
    for k, name in enumerate(["向右", "向左", "向上", "向下"]):
        for trend, steps in profiles.items():
            bg = backgrounds[(k + len(scenes)) % 2](rng)
            colour = BALL_COLOURS[int(rng.integers(len(BALL_COLOURS)))]
            pts = _path(6, DIRS[name], steps, rng)
            frames = [render(bg, (0, 0), (x, y, 26, colour), rng) for x, y in pts]
            scenes.append({"id": f"speed-{trend}-{name}", "task": "speed", "truth": trend, "frames": frames})

    # Task "cut": 5 frames before and 5 after a hard cut; does the ball keep its direction?
    for k, (name, verdict) in enumerate([(n, v) for v in ("一致", "相反") for n in ("向右", "向左", "向上", "向下")]):
        colour = BALL_COLOURS[k % len(BALL_COLOURS)]
        bg_a, bg_b = texture_bg(rng) if k % 2 else city_bg(rng), city_bg(rng) if k % 2 else texture_bg(rng)
        after_dir = name if verdict == "一致" else DIR_ORDER[(DIR_ORDER.index(name) + 4) % 8]
        before = [render(bg_a, (0, 0), (x, y, 28, colour), rng) for x, y in _path(5, DIRS[name], [46.0] * 4, rng)]
        after = [render(bg_b, (0, 0), (x, y, 28, colour), rng) for x, y in _path(5, DIRS[after_dir], [46.0] * 4, rng)]
        scenes.append({"id": f"cut-{verdict}-{name}", "task": "cut", "truth": verdict, "before": before, "after": after})
    return scenes


# --------------------------------------------------------------------------- inputs


QUESTIONS = {
    "direction": (
        "问题：画面里的球正在往哪个方向运动？方向以画面为准（向上 = 朝画面顶部，向右 = 朝画面右侧）。",
        DIR_ORDER + ["静止", "无法判断"],
    ),
    "pan": (
        "问题：画面内容整体在往哪个方向平移？方向以画面为准（向右 = 画面里的景物都朝右侧移动）。",
        ["向右", "向左", "向上", "向下", "静止", "无法判断"],
    ),
    "speed": ("问题：在这段画面里，球的速度是怎样变化的？", ["加速", "减速", "匀速", "无法判断"]),
    "cut": ("问题：切镜前后，球的运动方向是否一致？", ["一致", "相反", "无法判断"]),
}

CONDITIONS = {
    "direction": ["single", "frames", "strip", "ghost", "ghost+hint_v021", "ghost+hint", "single+hint", "traj", "traj+hint"],
    "pan": ["single", "frames", "strip", "ghost", "ghost+hint_v021", "ghost+hint", "single+hint", "traj", "traj+hint"],
    "speed": ["frames", "grid", "ghost", "traj", "traj+hint"],
    "cut": ["frames", "ab", "ab+hint"],
}


def _tile_strip(frames: list[Image.Image], cols: int, tile_w: int) -> Image.Image:
    tile_h = int(round(H * tile_w / W))
    rows = (len(frames) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tile_w + (cols - 1) * 6, rows * tile_h + (rows - 1) * 6), (16, 16, 20))
    for i, frame in enumerate(frames):
        tile = frame.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        d = ImageDraw.Draw(tile)
        d.rectangle((0, 0, 30, 26), fill=(0, 0, 0))
        d.text((10, 6), str(i + 1), fill=(255, 255, 255))
        canvas.paste(tile, ((i % cols) * (tile_w + 6), (i // cols) * (tile_h + 6)))
    return canvas


def build_input(scene: dict, condition: str) -> tuple[str, list[Image.Image]]:
    """Returns (context text, images) for one scene under one input form."""
    cfg = GhostConfig(max_width=960)
    task = scene["task"]
    if task == "cut":
        before, after = scene["before"], scene["after"]
        if condition == "frames":
            return (
                "下面是 6 张按时间顺序排列的视频画面：前 3 张是切镜前最后 3 帧，后 3 张是切镜后最初 3 帧。",
                before[-3:] + after[:3],
            )
        cut = compare_cut(before, after, cfg)
        text = TRAJ_PROMPT
        if condition == "ab+hint":
            text += f"\nmotion_hint：{cut.hint}"
        return text, [cut.image]

    frames = scene["frames"]
    last3 = frames[-3:]
    if condition == "single":
        return "下面是视频中的一帧画面。", [frames[-1]]
    if condition == "frames":
        return f"下面是 {len(frames)} 张按时间顺序排列（从旧到新）的连续视频画面。", list(frames)
    if condition == "strip":
        return "下面这张图把 3 帧连续视频画面从左到右（从旧到新）排成一行，左上角有编号。", [_tile_strip(last3, 3, 640)]
    if condition == "grid":
        return "下面这张图把 6 帧连续视频画面按编号 1→6（从旧到新）排成两行三列。", [_tile_strip(frames, 3, 480)]
    if condition == "single+hint":
        hint = compose_ghost_result(last3, cfg).motion.hint
        return f"下面是视频中的一帧画面。\n附带的运动分析 motion_hint：{hint}", [frames[-1]]
    if condition.startswith("ghost"):
        ghost_cfg = GhostConfig(max_width=960, object_hint=condition != "ghost+hint_v021")
        res = compose_ghost_result(last3, ghost_cfg)
        text = GHOST_PROMPT
        if "+hint" in condition:
            text += f"\nmotion_hint：{res.motion.hint}"
        return text, [res.image]
    if condition.startswith("traj"):
        res = compose_trajectory(frames, cfg)
        text = TRAJ_PROMPT if res.mode_used in ("trajectory", "fallback_grid") else GHOST_PROMPT
        if "+hint" in condition:
            text += f"\nmotion_hint：{res.hint}"
        return text, [res.image]
    raise ValueError(condition)


def build_prompt(scene: dict, context: str) -> str:
    question, options = QUESTIONS[scene["task"]]
    return (
        f"{context}\n\n{question}\n"
        f"只能从下列选项中选一个：{' / '.join(options)}。\n"
        '只输出 JSON，格式为 {"answer": "<选项>"}，不要输出其他内容。'
    )


def _jpeg(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=90)
    return buf.getvalue()


# --------------------------------------------------------------------------- providers


def _post(url: str, headers: dict, body: dict, timeout: float = 180.0) -> dict:
    data = json.dumps(body).encode("utf-8")
    last = ""
    for attempt in range(6):
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last = f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:300]}"
            if exc.code not in (408, 409, 429, 500, 502, 503, 504, 529):
                raise RuntimeError(last) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last = f"network: {exc}"
        time.sleep(min(40.0, 2.0 * 2**attempt))
    raise RuntimeError(f"gave up after retries: {last}")


PROVIDERS = {
    # name: (chat-completions URL, environment variable holding the key)
    "openai": ("https://api.openai.com/v1/chat/completions", "OPENAI_API_KEY"),
    # Gemini's OpenAI-compatible endpoint: same request shape, key sent as a Bearer token.
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", "GEMINI_API_KEY"),
}


def call_model(
    provider: str, model: str, prompt: str, images: list[Image.Image], effort: str | None, base_url: str = ""
) -> dict:
    url, key_env = PROVIDERS[provider]
    if base_url:  # any OpenAI-compatible gateway, e.g. http://localhost:8000/v1
        url = base_url.rstrip("/") + "/chat/completions"
    content = [{"type": "text", "text": prompt}]
    for im in images:
        b64 = base64.b64encode(_jpeg(im)).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    body = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "response_format": {"type": "json_object"},
    }
    if provider == "openai":
        body["max_completion_tokens"] = 4000
    if effort:
        body["reasoning_effort"] = effort
    out = _post(url, {"Authorization": f"Bearer {os.environ.get(key_env, '')}"}, body)
    if isinstance(out, list):  # Gemini wraps some errors in a list
        out = out[0]
    if "choices" not in out:
        raise RuntimeError(json.dumps(out, ensure_ascii=False)[:300])
    usage = out.get("usage") or {}
    return {
        "text": out["choices"][0]["message"].get("content") or "",
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "served_model": out.get("model"),
    }


def parse_answer(text: str, options: list[str]) -> str:
    try:
        value = str(json.loads(text).get("answer", "")).strip()
    except (ValueError, AttributeError):
        match = re.search(r'"answer"\s*:\s*"([^"]*)"', text or "")
        value = match.group(1).strip() if match else (text or "").strip()
    if value in options:
        return value
    if "向" + value in options:  # "右下" for "向右下"
        return "向" + value
    hits = [o for o in sorted(options, key=len, reverse=True) if o in value]
    return hits[0] if hits else "无效回答"


# --------------------------------------------------------------------------- run / report


def near_miss(task: str, truth: str, answer: str) -> bool:
    if task != "direction" or truth not in DIRS or answer not in DIRS:
        return False
    gap = abs(DIR_ORDER.index(truth) - DIR_ORDER.index(answer)) % 8
    return min(gap, 8 - gap) == 1


def summarize(path: Path) -> None:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [r for r in rows if "error" not in r]
    for r in rows:  # score from the stored reply, so parser fixes apply to old result files too
        r["answer"] = parse_answer(r.get("text", ""), QUESTIONS[r["task"]][1])
    models = sorted({r["model"] for r in rows})
    for model in models:
        print(f"\n=== {model}")
        for task, conditions in CONDITIONS.items():
            print(f"  [{task}]  {'condition':18s} {'correct':>9s} {'adjacent':>9s} {'abstain':>8s} {'images':>7s} {'prompt tok':>11s}")
            for cond in conditions:
                sel = [r for r in rows if r["model"] == model and r["task"] == task and r["condition"] == cond]
                if not sel:
                    continue
                ok = sum(r["answer"] == r["truth"] for r in sel)
                near = sum(near_miss(task, r["truth"], r["answer"]) for r in sel)
                abstain = sum(r["answer"] == "无法判断" for r in sel)
                tok = float(np.mean([r["prompt_tokens"] or 0 for r in sel]))
                imgs = float(np.mean([r["images"] for r in sel]))
                print(f"    {cond:22s} {ok:>4d}/{len(sel):<4d} {near:>9d} {abstain:>8d} {imgs:>7.1f} {tok:>11.0f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", choices=sorted(PROVIDERS), default="openai")
    ap.add_argument("--model")
    ap.add_argument("--base-url", default="", help="Override the API base URL with an OpenAI-compatible one (ends in /v1)")
    ap.add_argument("--out", default="vlm_eval_results.jsonl")
    ap.add_argument("--tasks", default="direction,pan,speed,cut")
    ap.add_argument("--conditions", default="", help="Comma-separated subset; default: all")
    ap.add_argument("--limit", type=int, default=0, help="Use only the first N scenes of each task")
    ap.add_argument("--effort", default="", help="reasoning_effort for OpenAI reasoning models (e.g. low)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--dump-dir", default="", help="Save the images of every input form here")
    ap.add_argument("--dry-run", action="store_true", help="Build all inputs but call no API")
    ap.add_argument("--summarize", default="", help="Only print the summary of an existing results file")
    args = ap.parse_args()

    if args.summarize:
        summarize(Path(args.summarize))
        return 0
    if not args.model and not args.dry_run:
        ap.error("--model is required")

    tasks = [t for t in args.tasks.split(",") if t]
    only = {c for c in args.conditions.split(",") if c}
    scenes = build_scenes(args.seed)
    per_task: dict[str, int] = defaultdict(int)
    jobs = []
    for scene in scenes:
        if scene["task"] not in tasks:
            continue
        per_task[scene["task"]] += 1
        if args.limit and per_task[scene["task"]] > args.limit:
            continue
        for cond in CONDITIONS[scene["task"]]:
            if not only or cond in only:
                jobs.append((scene, cond))

    out_path = Path(args.out)
    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if "error" not in r:
                    done.add((r["model"], r["scene"], r["condition"]))
    jobs = [j for j in jobs if (args.model, j[0]["id"], j[1]) not in done]
    print(f"{len(jobs)} calls to make ({len(done)} already in {out_path})", flush=True)

    dump = Path(args.dump_dir) if args.dump_dir else None
    if dump:
        dump.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def work(job) -> None:
        scene, cond = job
        context, images = build_input(scene, cond)
        if dump:
            for i, im in enumerate(images):
                im.save(dump / f"{scene['id']}__{cond.replace('+', '_')}__{i}.jpg", quality=90)
        if args.dry_run:
            return
        prompt = build_prompt(scene, context)
        row = {"model": args.model, "scene": scene["id"], "task": scene["task"], "condition": cond,
               "truth": scene["truth"], "images": len(images)}
        try:
            res = call_model(args.provider, args.model, prompt, images, args.effort or None, args.base_url)
            row.update(res)
            row["answer"] = parse_answer(res["text"], QUESTIONS[scene["task"]][1])
        except Exception as exc:  # noqa: BLE001 - one failed call must not stop the run
            row["error"] = str(exc)[:300]
        with lock:
            with out_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for n, _ in enumerate(pool.map(work, jobs), 1):
            if n % 25 == 0:
                print(f"  {n}/{len(jobs)}", flush=True)
    if not args.dry_run:
        summarize(out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
