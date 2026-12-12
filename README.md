# football-dribble-core

足球过人动作识别的**核心系统**：输入一段足球视频片段，输出"谁是完成过人的持球者"。

以**球权（球票）**为主判据，辅以相对运动幅度、幅度守卫、同步性守卫；证据不足时**主动弃权**，宁可不确定也不猜错人。

> 本仓库从 [football-dribble-analyzer](https://github.com/chichi692/football-dribble-analyzer) 抽离出的**纯识别核心**，不含数据采集、样本导出、分类器训练等实验代码。

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

依赖：`ultralytics`（YOLO）、`opencv-python`、`numpy`、`matplotlib`。建议 Python 3.9+。

### 2. 准备模型权重

系统需要两个 YOLO 模型（默认在仓库根目录的 `models/` 下）：

| 模型 | 默认路径 | 用途 | 可覆盖参数 |
|---|---|---|---|
| 姿态模型 | `models/yolo11s-pose.pt` | 跟踪人物 + 关键点 | `--pose-model` |
| 检测模型 | `models/yolo11s.pt` | 检测足球 | `--det-model` |

**方式一**（手动）：把权重下载后放到 `models/` 目录。

**方式二**（自动下载）：用短名参数，让 ultralytics 自动下载到缓存：

```bash
python scripts/analyze.py --input clip.mp4 --pose-model yolo11s-pose.pt --det-model yolo11s.pt
```

### 3. 运行识别

单个视频：

```bash
python scripts/analyze.py --input path/to/clip.mp4 --output runs/my_run
```

整个目录（批量处理目录下所有视频）：

```bash
python scripts/analyze.py --input path/to/clips_dir --output runs/my_run
```

只出指标、不渲染标注视频（更快）：

```bash
python scripts/analyze.py --input path/to/clips_dir --no-video
```

只处理前 N 个视频（调试用）：

```bash
python scripts/analyze.py --input path/to/clips_dir --limit 10
```

不指定 `--output` 时，自动生成 `runs/<数据集名>__<时间戳>/`。

---

## 输出

输出目录结构：

```
runs/my_run/
├── run_manifest.json        # 本次运行追溯信息（数据集/标签/参数/源码指纹）
├── summary.csv              # 所有视频的汇总表
├── summary.json             # 同上，JSON 格式
├── clip1_result.json        # 每个视频的详细结果
├── clip1_annotated.mp4      # 标注视频（标出过人者轨迹与球；--no-video 时不生成）
├── clip1_keyframe.jpg       # 关键帧
├── clip1_amplitude.png      # 各轨迹幅度曲线图
└── ...
```

### result.json 关键字段

| 字段 | 说明 |
|---|---|
| `winner_track_id` | 识别出的过人者轨迹 ID；`null` 表示**弃权**（未识别出可靠持球者） |
| `winner_bboxes` | 过人者逐帧 bbox：`[[frame, x1, y1, x2, y2], ...]` |
| `winner_anchor` | 锚点帧 `{frame, bbox}`，取完整在画面内、高度接近中位数的帧 |
| `confidence` | 置信度 0–1，基于人球距离 |
| `confidence_level` | 等级：`高`(≥0.8) / `中`(0.5–0.8) / `低`(<0.5) |
| `confidence_reason` | 置信度依据（如"人球距离 0.85"） |
| `decision_basis` | 判定依据的文字说明 |
| `runner_up_track_id` | 次选者轨迹 ID |
| `winner_amplitude` | 过人者的相对运动幅度 |
| `winner_motion_score` | 过人者的运动得分 |
| `winner_ball_share` | 过人者球票占比 |
| `winner_ball_dist_med` | 过人者人球距离中位数（身位） |
| `ball_votes` | 各轨迹的球票数（dict） |
| `tracks` | 所有有效轨迹的特征列表 |
| `fps` / `n_frames` / `resolution` | 视频基本信息 |
| `quadrant_fallback` | 是否触发了远景四象限兜底 |
| `ball_anchor_recovered` | 球锚点局部重检补回的帧数 |

---

## 目录结构

```
football-dribble-core/
├── src/dribble_analyzer/
│   ├── pipeline.py     主流水线：跟踪→球检测→拼接→选胜者→输出
│   ├── motion.py       轨迹特征(analyze_track) + 选胜者决策(pick_winner)
│   ├── track.py        人物跟踪、远景四象限兜底、轨迹片段拼接
│   ├── ball.py         球检测(含分块重检) + 球权投票
│   ├── config.py       所有可调阈值集中在 Config dataclass
│   ├── constants.py    常量（骨架连接、缩放比例等）
│   ├── cli.py          命令行入口：参数解析 + 批量处理 + 汇总输出
│   ├── draw.py         标注视频、幅度曲线图、关键帧渲染
│   ├── quality.py      质量指标与峰值帧选择
│   └── __init__.py
├── scripts/
│   └── analyze.py      薄壳入口（把 src/ 加入 sys.path）
├── requirements.txt
└── .gitignore
```

---

## 模块职责

- **`pipeline.py`** — 对外主函数 `process_video()`：调用跟踪、球检测、片段拼接、选胜者，写出 `result.json` 与可视化产物。
- **`motion.py`** — **核心决策**：`analyze_track()` 为每条轨迹计算幅度/运动得分/球距离等特征；`pick_winner()` 在候选中选出持球者，内含球权直判、相对运动裁决、幅度守卫、同步性守卫、弃权门。
- **`track.py`** — YOLO11-pose 跟踪人物；全画面检不到人时切四象限放大重检（救远景小人）；把断裂的轨迹片段拼接成完整轨迹。
- **`ball.py`** — 检测足球并把球票投给最近的人（按身位归一化距离）；球丢失时在锚点附近局部重检。
- **`config.py`** — 所有阈值集中在 `Config` dataclass，与 CLI 参数一一对应，便于扫参。
- **`cli.py` / `analyze.py`** — 命令行入口：解析参数、批量处理、写出 `summary.csv` / `summary.json` / `run_manifest.json`。

---

## 常用可调参数

完整参数见 `src/dribble_analyzer/cli.py`。常用项：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--conf` | 0.25 | 人物检测置信度阈值 |
| `--ball-conf` | 0.10 | 球检测置信度阈值 |
| `--possession-threshold` | 0.50 | 球权直判阈值：得票占比超此值直接判定 |
| `--conf-ref-dist` | 1.5 | 人球距离=此身位数时置信度为 1.0，越远越低 |
| `--main-candidates` | 4 | 候选池人数 |
| `--no-abstain` | 关 | 关闭弃权门（唯一候选证据不足时不再弃权） |
| `--no-quadrant` | 关 | 关闭远景四象限兜底 |
| `--no-recover` | 关 | 关闭球锚点局部重检 |
| `--no-stitch` | 关 | 关闭轨迹片段拼接 |
| `--no-video` | 关 | 不渲染标注视频/曲线图，仅输出指标（更快） |

---

## 识别原理（简述）

1. **跟踪** — YOLO11-pose 跟踪画面中的人，得到每条轨迹的逐帧 bbox + 关键点。
2. **球检测** — YOLO11 检测足球，把每一帧的球票投给离球最近的人（距离按人体高度归一化为"身位"）。
3. **候选过滤** — 去掉出镜过短、框过小的轨迹。
4. **选胜者**（`pick_winner`）：
   - **球权直判**：某人球票占比 ≥ `possession_threshold` → 直接选他。
   - **相对运动裁决**：否则比较各候选的相对运动幅度与得分，接近时用球权领先者补裁决。
   - **幅度守卫**：球票高度集中但领先者不贴球时，怀疑是"防守者贴身"假象，寻找更强替代者。
   - **同步性守卫**：球大幅运动而领先者几乎不动时，寻找更强替代者。
   - **弃权门**：唯一候选且缺乏球权证据、又离球较远时，**弃权**（返回 `null`），避免猜错人。
5. **远景兜底** — 全画面跟踪失败时，把每帧切成四象限放大重检，救远景小人。
6. **置信度** — `conf_ref_dist / 人球距离（身位）`，封顶 1.0；无球数据时给 0.5。

---

## FAQ

**Q: 报错找不到模型权重？**
A: 把 `yolo11s-pose.pt` 和 `yolo11s.pt` 放到 `models/` 目录；或加 `--pose-model yolo11s-pose.pt --det-model yolo11s.pt` 用短名让 ultralytics 自动下载。

**Q: `winner_track_id` 是 `null`（弃权）是什么意思？**
A: 系统认为没有足够证据确定持球者（如唯一候选离球太远、球可见帧太少），宁可弃权也不猜。可加 `--no-abstain` 关闭弃权门，但会增加误判风险。

**Q: 怎么批量处理一个文件夹？**
A: `--input` 直接给目录路径即可，会处理目录下所有视频文件。

**Q: 输出目录在哪？**
A: `--output` 指定；不指定时自动生成 `runs/<数据集名>__<时间戳>/`。`runs/` 已被 `.gitignore` 排除，不会进版本库。

**Q: 如何作为库调用而不是命令行？**
A: 核心函数是 `src/dribble_analyzer/pipeline.py` 里的 `process_video(model, det_model, video_path, out_dir, cfg)`，`cfg` 是 `config.Config` 实例。参考 `cli.py` 的调用方式。
