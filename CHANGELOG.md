# 更新记录

## v0.3.0（未发布，基于 v0.2.1）

详细方案、实测数字与局限见 [docs/v0.3.0-design.md](docs/v0.3.0-design.md)。

### 新增

- **物体级方向识别**：`track_objects()` 输出每个运动物体的方向、位置、位移、速度趋势、卡顿提示，以及镜头整体平移。3 帧以上时自动写入 `motion_hint`（`GhostConfig.object_hint` 可关）。
- **轨迹模式**：`compose_trajectory()`、CLI `ghost-vision trajectory`、MCP `ghost_trajectory`。把 3–8 帧压成一张带编号路径的图。
- **镜头衔接对比**：`compare_cut()`、`continuity_report()`、CLI `ghost-vision continuity`、MCP `ghost_cut_continuity`。逐个硬切输出 A|B 对比图与判定。
- `ghost-vision prompt --kind trajectory` 及对应的中英文提示词。
- `benchmarks/synthetic_direction.py`：带标准答案的方向识别基准。
- `benchmarks/vlm_eval.py`：视觉模型评测脚本，对比多种输入形式下模型的正确率与 token 消耗；结果在 `benchmarks/results/`，第二轮（gpt-6.3-astra、Gemini 4、Claude 5.5）见 [docs/vlm-eval-2026-12-17-round2.md](docs/vlm-eval-2026-12-17-round2.md)。
- `tests/test_trajectory.py`：37 项新测试。
- **动画追踪**：变化中心法给不出轨迹的区域，改用像素块匹配再试一次，能跟住一拍二的停格、边转边动的道具、从静止起步的动作（`TrackConfig.appearance_fallback` 可关）。轨迹新增 `method` 字段。
- **短溶变检测与指定切点**：`detect_cuts` 默认能找出约 0.25 秒以内的溶变；`continuity_report` / CLI / MCP 新增 `cut_times`（全部分析，不受数量上限）与 `sheet`（8 个切点一张总览）。混合帧自动剔除。
- **单镜汇总图**：`shot_sheets()`、CLI `ghost-vision sheets`、MCP `ghost_shot_sheets`，每个镜头一张残影拼图。
- 大面积变化但镜头没动时，提示改为明说「镜头基本没动」。
- `tests/test_animation.py`：22 项新测试；详情见 [docs/animation-and-cuts-2026-12-18.md](docs/animation-and-cuts-2026-12-18.md)。

### 修复

- 低对比度运动目标被判为「运动」但尾迹画不出来：差分阈值自动降档重试。
- 硬切落在较旧两帧之间时，上一个镜头的内容被混进残影：现在丢弃最旧一帧。
- MCP 输出图片一律按 JPEG 编码、与文件后缀不符：现在按后缀选格式，未知后缀报错。
- CLI 在文件不存在或参数不合法时抛出整段 traceback：现在输出一行错误并返回 2。
- 镜头在大片纯色背景（天空、墙面）上平移时被误报成多个运动物体：新增针对这类平移的镜头判据；此时 `motion_hint` 会以「镜头：画面整体…平移」开头。
- 镜头推拉时 `motion_hint` 误说「局部小目标变化」，把模型带偏：大部分画面都在变时改为明说「可能是镜头推拉、旋转，计算无法判断」；渐变、闪光单独说明是明暗变化；焦点偏离中心的推拉不再报成平移。
- 判断不了方向时不再硬发残影图：3 帧改发横排三连格（`strip_1x3`，`scene_cut=False`），轨迹模式改发带编号的多宫格（`fallback_grid`）。可用 `GhostConfig.tile_on_wide_change=False` 或 CLI `--no-strip` 关闭。

### 需要留意

- `strip_1x3` 不再只代表切镜，判断切镜请看 `scene_cut`；`motion_detail` 新增 `change_spread`、`wide_change`。

- 切点数量会比以前多：短溶变现在也算切点，只要硬切请用 `soft_cuts=False` / `--hard-cuts-only`。
- 切点一侧有动静但追踪不到时，判定由 `motion_starts` / `motion_stops` 改为 `unclear`；新增判定 `no_cut`。
- 画面有局部变化时更慢：一集动画的四个镜头实测，6 帧轨迹图中位 162 → 约 300 ms，3 帧残影图 106 → 167 ms。
- `motion_hint` 文本前面可能多出物体描述；开启物体提示后每次合成多约 20 ms（3 帧）。
- 没有删除或重命名原有接口。

### 验证

- 单元测试 66/66 通过。
- 合成基准 640 例：答对 597，答错 0，放弃 43（v0.2.1 全局提示答对 0）。
- 真实静态镜头误报扫描 0/72；复杂运动画面多数放弃判断。
- 视觉模型评测（`gpt-5.5`、`gpt-5.4-mini`，58 个合成场景，852 次调用）：带 v0.3.0 提示时方向题 29–30/30；只看图时轨迹图 25–26/30、三帧残影图 12–21/30、三连格 13–26/30。详见 [docs/vlm-eval-2026-12-17.md](docs/vlm-eval-2026-12-17.md)。
- 真实视频（32 个，302 组画面，未随仓库分发）：报出的物体方向 39 条里 37 条与稠密光流相差不超过 45°，近静止画面 0 误报。`gpt-6.3-astra` 的 34 道推拉镜头题，轨迹模式 + 提示从 16 升到 34，残影模式 + 提示从 8 升到 30。实拍视频尚未评测。
