"""足球过人动作识别 - draw 模块。"""
from pathlib import Path

import cv2
import numpy as np

from .constants import SKELETON
from .quality import select_peak_frame


def draw_annotated(video_path: Path, info, analyses, winner, out_path: Path,
                   balls=None, basis=""):
    color_win = (0, 200, 0)
    color_other = (200, 160, 0)
    label_of = {a["track_id"]: a for a in analyses}
    balls = balls or {}

    cap = cv2.VideoCapture(str(video_path))
    fps = info["fps"] or 25.0
    writer = None
    best_frame, fi = None, 0
    winner_id = winner["track_id"] if winner else None

    # 关键帧取"过人者确实在球边"的帧里动作幅度最大的一帧。
    # 轨迹在两人交叉处可能漂到别人身上，若只看速度峰值容易截到错误身体。
    target_fi = None
    if winner_id is not None:
        items = info["tracks"].get(winner_id, [])
        target_fi, _ = select_peak_frame(
            [(f, kp, box) for f, kp, box in items],
            winner.get("speed_frames") or [],
            winner.get("speed_curve") or [],
            balls)
        if target_fi is None and items:
            target_fi = min(f for f, _, _ in items)
    else:
        # 弃权时取中间帧作为关键帧，方便确认"这段确实没人过人"
        target_fi = max(0, info["n_frames"] // 2)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                     fps, (w, h))
        for tid, kp, box in info["frame_dets"].get(fi, []):
            is_win = tid == winner_id
            color = color_win if is_win else color_other
            x1, y1, x2, y2 = [int(v) for v in box]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if is_win else 2)
            if is_win:
                for a, b in SKELETON:
                    if kp[a, 2] > 0.3 and kp[b, 2] > 0.3:
                        cv2.line(frame, tuple(kp[a, :2].astype(int)),
                                 tuple(kp[b, :2].astype(int)), color, 2)
            a = label_of.get(tid)
            if a:
                if is_win:
                    tag = f"DRIBBLER ID{tid} amp={a['amplitude']:.3f}"
                elif "motion_score" in a:
                    # 只有进入最终候选的人才显示相对运动得分
                    tag = f"ID{tid} score={a['motion_score']:.2f} amp={a['amplitude']:.3f}"
                else:
                    tag = f"ID{tid} amp={a['amplitude']:.3f}"
                cv2.putText(frame, tag, (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        if fi in balls:
            bx, by = int(balls[fi][0]), int(balls[fi][1])
            cv2.circle(frame, (bx, by), 10, (0, 255, 255), 2)
        if winner_id is not None:
            basis_en = {
                "唯一候选": "only candidate",
                "球权归属（持球者）": "ball possession",
                "球权归属（辅助判定）": "ball possession (tie-break)",
                "相对运动（人球距离变化/转身角）": "relative motion (ball distance / body turn)",
                "动作幅度（回退）": "motion amplitude (fallback)",
            }.get(basis, "relative motion")
            txt = f"picked (green): {basis_en}"
            cv2.putText(frame, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 2)
        else:
            txt = "abstain (no supporting evidence)" if basis.startswith("弃权") \
                else "no usable track"
            cv2.putText(frame, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 2)
        if fi == target_fi:
            best_frame = frame.copy()
        writer.write(frame)
        fi += 1
    cap.release()
    if writer is not None:
        writer.release()
    return best_frame, fi


def safe_stem(video_path: Path) -> str:
    stem = video_path.stem
    for ch in '<>:"/\\|?*':
        stem = stem.replace(ch, "_")
    return stem[:120]


def plot_curves(analyses, winner, out_path: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    plt.figure(figsize=(8, 3.6))
    has_line = False
    for a in analyses:
        if not a["speed_curve"]:
            continue
        has_line = True
        x = np.arange(len(a["speed_curve"])) + a["speed_start_frame"]
        is_win = winner is not None and a["track_id"] == winner["track_id"]
        plt.plot(x, a["speed_curve"], linewidth=2.4 if is_win else 1.4,
                 label=f"ID{a['track_id']} (score {a.get('motion_score', 0):.2f}, amp {a['amplitude']:.3f})",
                 color="#1a9c3d" if is_win else "#8a8a8a")
    plt.xlabel("frame")
    plt.ylabel("normalized motion amplitude per frame")
    plt.title("Motion amplitude comparison")
    plt.grid(alpha=0.3)
    if has_line:
        plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()
    return True
