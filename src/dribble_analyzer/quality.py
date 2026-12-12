"""导出样本的轨迹质量指标与窗口峰值帧选择。

这里的指标只依赖 pipeline 已输出的 winner 轨迹（逐帧 bbox）和 analyze_track
的逐帧动作幅度，不参与任何识别决策，供阶段 1「导出 + 质量门控」使用。
"""
import numpy as np

from .constants import foot_point


def _box_h(box) -> float:
    return max(float(box[3]) - float(box[1]), 1.0)


def _box_c(box):
    return ((float(box[0]) + float(box[2])) / 2.0,
            (float(box[1]) + float(box[3])) / 2.0)


def box_iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = ((a[2] - a[0]) * (a[3] - a[1])
            + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return float(inter / area) if area > 0 else 0.0


def boxes_by_frame(bboxes):
    """[frame, x1, y1, x2, y2] 列表 -> {frame: [x1, y1, x2, y2]}。"""
    return {int(b[0]): [float(v) for v in b[1:5]] for b in bboxes}


def interpolate_boxes(by_f, n_frames):
    """对缺失帧按时间线性插值，返回逐帧 bbox 数组（仅用于裁切，不改变 present 判定）。"""
    if not by_f:
        return None
    frames = sorted(by_f)
    arr = np.array([by_f[f] for f in frames], dtype=np.float64)
    f_all = np.arange(max(1, n_frames), dtype=np.float64)
    out = np.empty((len(f_all), 4), dtype=np.float64)
    for k in range(4):
        out[:, k] = np.interp(f_all, frames, arr[:, k])
    return out


def select_peak_frame(items, speed_frames, speed_curve, balls, near_ratio=1.0):
    """在"人球距离 <= near_ratio 身位"的帧里取动作幅度峰值帧。

    items: [(frame, kp, box)]；speed_frames/speed_curve 为 analyze_track 的逐帧幅度。
    球不可用（无球检测）时退回全部有效帧的幅度峰值。
    返回 (peak_frame, n_near)；无可用帧时返回 (None, 0)。
    """
    if not items:
        return None, 0
    present = {int(fi) for fi, _, _ in items}
    box_of = {int(fi): box for fi, _, box in items}
    foot_of = {int(fi): foot_point(kp, box) for fi, kp, box in items}
    speed = {int(f): float(v) for f, v in zip(speed_frames, speed_curve)}
    near = []
    for f in speed_frames:
        f = int(f)
        if f not in present or not balls or f not in balls:
            continue
        bh = _box_h(box_of[f])
        d = float(np.hypot(balls[f][0] - foot_of[f][0],
                           balls[f][1] - foot_of[f][1]) / bh)
        if d <= near_ratio:
            near.append(f)
    pool = near or [int(f) for f in speed_frames if int(f) in present]
    if not pool:
        return None, len(near)
    return max(pool, key=lambda f: speed.get(f, 0.0)), len(near)


def ball_contact_frame(by_f, balls):
    """姿态不可用时的兜底窗口中心：取"脚点（框底中点）离球最近"的帧。

    远景片段关键点置信度普遍不足，算不出逐帧动作幅度，但球与人的相对位置
    仍能指示触球时刻，比 pipeline 的静态锚点帧更接近动作发生的瞬间。
    """
    if not balls:
        return None
    best, best_d = None, float("inf")
    for f, box in by_f.items():
        if f not in balls:
            continue
        h = _box_h(box)
        cx = (float(box[0]) + float(box[2])) / 2.0
        d = float(np.hypot(balls[f][0] - cx, balls[f][1] - float(box[3]))) / h
        if d < best_d:
            best, best_d = f, d
    return best


def window_metrics(bboxes, start, end, fps=None):
    """统计 [start, end] 窗口内主体轨迹的质量指标。

    bboxes: pipeline 输出的 winner_bboxes（[[frame, x1, y1, x2, y2], ...]）。
    返回 coverage / max_gap / fragments / id_switches / jitter_med / scale_cv 等。
    max_gap 同时给出帧数与秒数：语料里 25fps 与 60fps 混杂，按帧门控会让
    60fps 片段被明显低估，门控实际用秒数。
    """
    start, end = int(start), int(end)
    if end < start:
        end = start
    wlen = end - start + 1
    by_f = {f: b for f, b in boxes_by_frame(bboxes).items() if start <= f <= end}
    frames = sorted(by_f)
    present = len(frames)
    coverage = present / wlen if wlen else 0.0

    max_gap, gap = 0, 0
    for f in range(start, end + 1):
        if f in by_f:
            gap = 0
        else:
            gap += 1
            max_gap = max(max_gap, gap)

    fragments, prev = 0, None
    for f in frames:
        if prev is None or f - prev > 1:
            fragments += 1
        prev = f

    hs = [_box_h(b) for b in by_f.values()]
    scale_cv = float(np.std(hs) / np.mean(hs)) if hs else 0.0

    # 相邻中心位移按框高归一化：中位数即抖动，超过 1 个身位且框几乎不重叠
    # 视为疑似 ID 切换（镜头平移通常伴随框位移但重叠仍在）
    jit, switches = [], 0
    for f in frames:
        if f + 1 not in by_f:
            continue
        a, b = by_f[f], by_f[f + 1]
        h = 0.5 * (_box_h(a) + _box_h(b))
        (ax, ay), (bx, by) = _box_c(a), _box_c(b)
        d = float(np.hypot(bx - ax, by - ay) / max(h, 1.0))
        jit.append(d)
        if d > 1.0 and box_iou(a, b) < 0.1:
            switches += 1

    return {
        "window": [start, end],
        "window_frames": wlen,
        "frames_present": present,
        "coverage": round(coverage, 3),
        "max_gap": max_gap,
        "max_gap_sec": round(max_gap / fps, 3) if fps else None,
        "fragments": fragments,
        "id_switches": switches,
        "jitter_med": round(float(np.median(jit)), 3) if jit else 0.0,
        "jitter_p90": round(float(np.percentile(jit, 90)), 3) if jit else 0.0,
        "scale_cv": round(scale_cv, 3),
    }


def passes_gate(metrics, shoulder_ratio=None, min_coverage=0.8,
                max_gap_sec=0.2, max_id_switch=1, min_shoulder=None):
    """入集门控。返回 (是否通过, 未通过原因列表)。"""
    reasons = []
    if metrics["coverage"] < min_coverage:
        reasons.append(f"coverage {metrics['coverage']:.2f} < {min_coverage}")
    gap_sec = metrics.get("max_gap_sec")
    if gap_sec is not None and gap_sec > max_gap_sec:
        reasons.append(f"max_gap {gap_sec:.2f}s > {max_gap_sec}s")
    if metrics["id_switches"] > max_id_switch:
        reasons.append(f"id_switches {metrics['id_switches']} > {max_id_switch}")
    if (min_shoulder is not None and shoulder_ratio is not None
            and shoulder_ratio < min_shoulder):
        reasons.append(f"shoulder {shoulder_ratio:.2f} < {min_shoulder}")
    return (not reasons), reasons
