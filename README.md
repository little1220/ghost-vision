# Ghost Vision v0.3.0（时序残影 · 运动轨迹 · 镜头衔接）

让只能看静态图的视觉大模型（VLM），用**单张图的 Token 成本**读懂连续动作、视角转向与运动轨迹。

## 效果对比（VRChat 3D 视角实测）

| 普通单帧抽图（看不出是否在动） | Ghost Vision 三帧残影 |
| :---: | :---: |
| ![普通单帧](assets/demo_single_frame.png) | ![三帧时序残影](assets/demo_ghost_3frame.png) |
| 模型只知道「画面里有个角色站在大厅」，无法判断镜头有没有转、往哪边转。 | 虚化残影在右、清晰主体在左——模型单看这一张图就能读出「画面整体向左平移（视角正在向右转）」。 |

---

## v0.3.0 新增：看懂「谁往哪动」和「镜头接不接得上」

> 方案、实测数字与局限的完整记录见 [docs/v0.3.0-design.md](docs/v0.3.0-design.md)，视觉模型评测见 [docs/vlm-eval-2026-12-17.md](docs/vlm-eval-2026-12-17.md)，改动清单见 [CHANGELOG.md](CHANGELOG.md)。

| 轨迹模式：一张图读出整段动作 | 镜头衔接对比：切前 A / 切后 B |
| :---: | :---: |
| ![轨迹模式](assets/demo_trajectory.png) | ![镜头衔接](assets/demo_cut_continuity.png) |
| `目标①（现位于右下）向右下移动约 69% 画面宽度，加速` | `reversed`：主体方向相反（切前向右，切后向左），可能越轴 |

1. **物体级方向识别**：3 帧以上时，`motion_hint` 会直接写出每个运动物体的方向、位置、位移和速度趋势，例如 `目标①（现位于中央）向右移动约 23% 画面宽度，匀速`。镜头在平移时会先做补偿再判断。（`GhostConfig(object_hint=False)` 可关闭。）
2. **轨迹模式（`trajectory`）**：把 3–8 帧压成一张图。最新帧实色，早先位置是逐渐变淡的残影，编号圆点连成路径（1 最早），圆点间距就是每一步的快慢，能看出加速、减速和卡顿。
3. **镜头衔接对比（`continuity`）**：自动找出视频里的硬切和约 0.25 秒以内的短溶变（也可以用 `--cut-times` 直接给切点），逐个输出 A|B 对比图和判定（`consistent` 一致 / `reversed` 反向 / `changed` 改变 / `motion_starts` / `motion_stops` / `different_kind` / `no_motion` / `unclear` / `no_cut` 给定时间处没有切换），并提示越轴与速度突变。
4. **单镜汇总图（`sheets`）**：长片每个镜头只出一张 2×3 残影拼图，每格取该时间段动作最大的一刻，适合整集批审。

**实测（可复现）**：带标准答案的合成基准 640 例，答对 597、**答错 0**、放弃 43；同一批数据上 v0.2.1 的全局方向提示答对 0。真实静态镜头误报 0/72。

**喂给视觉模型的效果**（`gpt-5.5` / `gpt-5.4-mini`，30 道合成方向题，括号内为输入 token）：

| 输入 | gpt-5.4-mini | gpt-5.5 |
| --- | :---: | :---: |
| 三张原图（1972） | 20 | 30 |
| 三帧残影图（917） | 12 | 21 |
| 轨迹图（937） | 25 | 26 |
| 残影图 + v0.2.1 提示（952） | 12 | 26 |
| 残影图 + v0.3.0 提示（969） | 29 | 30 |
| 单帧 + v0.3.0 提示（794） | 30 | 30 |

文字提示是最有效的部分；只看图时轨迹图最划算，三帧残影图单独使用并不比直接拼三连格好。样本小、全是合成画面，细节与边界见评测文档。

**目前做不到的**（设计上宁可放弃判断也不猜；合成基准里零错误，但真实复杂画面中报告的少量轨迹没有逐条人工核对）：
- 少于 3 帧不给方向；位移小于画面宽度约 2% 的小目标不报告；
- 相邻两帧位移超过画面宽度 20% 的极快目标、快速平移镜头里的快速目标容易漏掉；
- 全画面都在动的镜头（密集运动、动作戏、带视差的 3D 运镜）基本只会返回「无法判断」/`unclear`，真实影视片段的衔接判断目前还不实用；
- 往复、折返运动，以及原地旋转、原地放大不报告方向；
- 2D 动画里的表情、口型、发丝等细小动作不报告，只追踪看得出位移的手、道具和人物；
- 视觉模型评测只做了合成画面（第二轮已补测 gpt-6.3-astra、Gemini 4 与 Claude 5.5，见 [docs/vlm-eval-2026-12-17-round2.md](docs/vlm-eval-2026-12-17-round2.md)）和少量真实成片，实拍视频还没有测；
- 推近 / 拉远镜头算不出来，只会明说「无法判断」并改发拼图让模型自己看（真实画面 34 题：轨迹模式的六宫格对 34，3 帧模式的三连格 + 提示对 30，很慢的推拉仍会漏）；超过约 0.25 秒的长溶变、淡入淡出默认检不出来，请用 `--cut-times` 指定。

---

## v0.2.1 核心升级

1. **差分实色本体 + 忠实原色尾迹（`--mode diff`，默认）**：
   - 静止背景、UI 文字以及**最新帧运动本体保持 100% 实色锐利**，不再把主体压成半透明灰影；
   - 运动掩码基于**未模糊原帧**计算，高纹理草地/字幕背景绝不误判串色；
   - 尾迹保留物体原本色相、仅做逐层降饱和/减亮与底层虚化（避免强染色把黄球染成绿球/橙球），遇全屏转视角自动切强主体防糊混叠。（依然保留 `--mode blend` 经典 55/30/15 模式与可选 `--tint`。）
2. **三档自适应路由（默认开启，支持小目标检测）**：
   - **静止画面**（同时满足全图均值 `< 0.015` 且 3×3 局部峰值 `< 0.09`）→ 输出 100% 纯净原图，绝不误杀 40px 小球/鼠标/远处角色；
   - **连续运动** → 输出 Ghost Vision 残影图；
   - **硬切镜头 / 极速甩枪**（像素差 `>= 0.32`）→ 自动拼成 **1×3 横排三连格**，同样只花 1 张图 Token，却完整保住切镜前后的线索；
   - **大部分画面都在变、又算不出方向**（如镜头推拉）→ 同样改发三连格，轨迹模式则改发带编号的多宫格。`--no-strip` 可关闭。
3. **2 毫秒数学方向锚点（`motion_hint`）**：
   - 内部基于 2D FFT 相位相关在 ~1–2ms 内算出平移方向、变化强度与静止象限，随 JSON 一并吐出（如 `整体画面向左移动（疑似视角右转），右上区域静止，变化强度 0.14`），彻底治好 VLM 偶尔左右说反的老毛病。
4. **MCP 1.x / 2.x 双兼容 + 一轮直接回图（`ImageContent`）**：
   - 同时兼容新版 `mcp 2.x`（`MCPServer`）与旧版 `mcp 1.x`（`FastMCP`）；
   - `ghost_capture_screen` 和 `ghost_from_images` 默认直接随结果返回 Base64 图片本体，AI **一次工具调用直接睁眼看屏**，省去二次 `read_file` 延迟。
5. **长视频可自定义抽帧策略（Fast-Seek / 区间切片 / 全量可选）**：
   - 支持 `--max-frames` 自由指定采样点数、`--seek-mode auto|fast|full` 自由切换跳点抽帧或全量连续解码，还支持 `--start-sec` / `--end-sec` 只切视频里的指定时间段精细查看，不再写死固定帧数，也不会把长视频狂写几千张 PNG 塞爆硬盘。

---

## 安装

```bash
# 基础安装（命令行 + Python 库，处理图片/视频）
pip install -e .

# 同时启用 MCP 插件服务 + 实时截屏模式
pip install -e ".[all]"
```

> 处理本地视频文件需要系统已安装 `ffmpeg`（或在参数中通过 `--ffmpeg-path` 指定路径）。

---

## 命令行用法（CLI）

### 1. 处理本地视频文件（可自由调采样点数、抽帧模式与时间区间）
```bash
# 按需指定采样点数（自动长视频跳点抽帧）
ghost-vision video demo.mp4 -o ./out_ghost --fps 8 --max-frames 24

# 只要 01:10 ~ 01:25 这 15 秒全量连续解码
ghost-vision video demo.mp4 -o ./out_ghost --seek-mode full --start-sec 70 --end-sec 85
```
想切回经典 `55% / 30% / 15%` 混叠模式：
```bash
ghost-vision video demo.mp4 -o ./out_ghost --mode blend --tint --fps 8 --max-frames 12
```

### 2. 手动合并 3 张顺序截图（旧 → 新）
```bash
ghost-vision images frame_1.png frame_2.png frame_3.png -o ghost.jpg
```

### 3. 实时抓取屏幕连拍（适合 VRChat / 游戏陪玩 / 桌面伴侣）
```bash
ghost-vision screen -o live_ghost.jpg --interval 0.25 --monitor 1
```

### 4. 轨迹模式：多帧压成一张带编号路径的图
```bash
# 直接给 3~8 张顺序图片（旧 → 新）
ghost-vision trajectory f1.png f2.png f3.png f4.png f5.png -o traj.jpg

# 或从视频第 12.5 秒起取 6 帧（按 12fps 取样）
ghost-vision trajectory --video demo.mp4 --at 12.5 --frames 6 --fps 12 -o traj.jpg
```
终端会打印所用模式和一行 `Motion hint`（如 `目标①（现位于中央）向右移动约 44% 画面宽度，匀速`）。每个目标的结构化数据 `tracks`（方向、位移、速度趋势、路径点）通过 Python 接口或 MCP 工具获取。跟踪不到可信轨迹时自动退回普通残影图；大部分画面都在变（如镜头推拉）时改发带编号的多宫格 `fallback_grid`（模式名都以 `fallback_` 开头）。

### 5. 镜头衔接检查：逐个切点输出 A|B 对比图
```bash
ghost-vision continuity demo.mp4 -o ./cuts --frames-per-side 5 --fps 12

# 已知剪辑点：全部分析，不受 --max-cuts 限制；--sheet 另外输出每张 8 个切点的总览图
ghost-vision continuity demo.mp4 -o ./cuts --cut-times 3.9,9.8,18.7 --sheet
```
短溶变的混合帧会自动剔除，给的时间是溶变的起点、中点或终点都可以。只要硬切时加 `--hard-cuts-only`。
每个切点生成一张 `cut_序号_时间ms.jpg`，并在输出目录写入 `continuity_report.json`（判定、说明、速度比）。

### 6. 整片批审：每个镜头一张汇总图
```bash
ghost-vision sheets demo.mp4 -o ./sheets                              # 自动分镜，每镜 2 行 3 列
ghost-vision sheets demo.mp4 -o ./sheets --cut-times 3.9,9.8 --rows 2 --cols 2
```
输出 `shot_序号_起始ms.jpg` 和 `shot_sheets.json`（每格的时间与提示）。

### 7. 获取配套 VLM 提示词
```bash
ghost-vision prompt --lang zh                    # 残影图
ghost-vision prompt --lang zh --kind trajectory  # 轨迹图 / A|B 衔接图
```

---

## 作为 MCP 插件接入（Antigravity / Claude / Cursor / DSH 等）

安装 `pip install -e ".[all]"` 后，在你的 MCP 配置文件中加入：

```json
{
  "mcpServers": {
    "ghost-vision": {
      "command": "ghost-vision-mcp"
    }
  }
}
```

提供 7 个工具：
- `ghost_from_video`：视频抽帧并输出 Ghost Vision 2.0 序列与逐帧 `motion_hint`（长视频自动 Fast-Seek）
- `ghost_from_images`：合并多张顺序图并直接返回 `ImageContent` + `motion_hint`
- `ghost_capture_screen`：实时连拍屏幕 3 帧并一轮直接返回 `ImageContent` + `motion_hint`
- `ghost_trajectory`：把 3~8 帧（图片列表，或视频 + 起始秒数）合成一张轨迹图，返回 `ImageContent` + 每个目标的 `tracks`
- `ghost_cut_continuity`：检查视频各切点的运动衔接，返回逐切点判定与前几张 A|B 对比图；`cut_times` 指定切点，`sheet=true` 把 8 个切点拼成一张
- `ghost_shot_sheets`：整片批审，每个镜头返回一张残影汇总图
- `get_ghost_vision_prompt`：返回教模型读图的系统提示词（`kind="ghost"` 残影图，`kind="trajectory"` 轨迹图 / 衔接图）

---

## Python 调用示例

```python
from PIL import Image
from ghost_vision import GhostConfig, compose_ghost_result

frames = [Image.open("t0.png"), Image.open("t1.png"), Image.open("t2.png")]
res = compose_ghost_result(frames, GhostConfig(mode="diff", adaptive=True))
res.image.save("ghost.jpg")
print(res.mode_used, res.motion.hint)
```

轨迹与镜头衔接：

```python
from ghost_vision import compose_trajectory, compare_cut, continuity_report

# 一小段连续帧（旧 → 新）→ 一张轨迹图
traj = compose_trajectory(frames)          # frames 为 3~8 张 PIL 图片
traj.image.save("traj.jpg")
for t in traj.tracking.tracks:
    print(t.direction, t.distance_pct, t.speed_trend, t.notes)

# 已经手头有切前 / 切后两组帧（每组至少 3 帧）
cut = compare_cut(frames_before, frames_after)
cut.image.save("cut.jpg")
print(cut.verdict, cut.hint)

# 或者直接扫整段视频的切点；已知剪辑点时传 cut_times
report = continuity_report("demo.mp4", "./cuts")
report = continuity_report("demo.mp4", "./cuts", cut_times=[3.9, 9.8], sheet=True)

# 每个镜头一张汇总图
from ghost_vision import shot_sheets
shot_sheets("demo.mp4", "./sheets")
```

---

## 极简免安装脚本（Copy-Paste 版）

如果你只想把经典三帧残影逻辑直接抄进自己的项目、不想装包，看 [examples/minimal_3frame.py](examples/minimal_3frame.py)（40 行纯 Pillow + NumPy，直接跑目录里的 PNG 序列，支持 `--tint`）。

---

## 附赠：给视觉大模型的提示词

```text
你看到的图片经过了「Ghost Vision 时序残影」处理，用来在单张图里表达连续动作：
- 画面主体与静止背景（UI/文字）保持 100% 清晰实色，代表「当前最新帧」（新来的）；
- 运动物体的尾迹保留物体原本颜色，按时间由远到近呈现「淡且虚化的远残影（t-2）→ 半透明近残影（t-1）→ 清晰实色本体（现在 t0）」；
- 若遇到硬切镜头、剧烈跳变，或大部分画面都在变（如镜头推拉），画面会自动切换为「左→中→右 1×3 横排三连格」，每格是一帧完整画面（最左最早，最右最新），没有残影，请逐格对比；
- 如附带 motion_hint 字段，请结合其中的数学位移方向一起判断，不要把残影误判成多个独立物体。
```
