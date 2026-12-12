"""足球过人动作识别 - 主流水线模块。"""
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from .ball import detect_ball, detect_ball_tiled, recover_ball_side, ball_votes
from .config import Config
from .draw import draw_annotated, plot_curves, safe_stem
from .motion import analyze_track, pick_winner
from .track import track_video, track_video_tiled, merge_fragments


def confidence_of(winner, cfg: Config = None):
    """给"选出的人就是持球者"打置信度：人球距离越近越可信。

    置信度 = conf_ref_dist / 人球距离（身位），封顶 1.0；没有球数据时给 0.5。
    ≥0.8 高、0.5–0.8 中、<0.5 低。
    """
    cfg = cfg or Config()
    if winner is None:
        return None, None, "无可用轨迹"
    dist = float(winner.get("ball_dist_med", 0.0) or 0.0)
    if dist <= 0:
        score, reason = 0.5, "球不可用"
    else:
        score = round(min(1.0, max(0.2, cfg.conf_ref_dist / dist)), 2)
        reason = f"人球距离 {dist:.2f}"
    level = "高" if score >= 0.8 else ("中" if score >= 0.5 else "低")
    return score, level, reason


def _build_analyses(info, balls, cfg: Config):
    """对 info 里的每条轨迹跑 analyze_track，过滤掉过短/无效轨迹，按幅度降序。"""
    analyses = []
    for tid, items in info["tracks"].items():
        a = analyze_track(items, info["n_frames"], balls, cfg)
        if a is None:
            continue
        a["track_id"] = tid
        analyses.append(a)
    analyses.sort(key=lambda a: a["amplitude"], reverse=True)
    return analyses


def _needs_quadrant(analyses, n_frames: int, decoded_frames: int) -> bool:
    """全画面没有可靠轨迹时返回 True。

    仅剩虚拟轨迹（ID≥10000）且最大出镜帧数不足 20% 时，也视为
    "全画面跟踪失败"，交给四象限重检；但 decoded==0 说明全画面
    没产出任何基准轨迹，此时虚拟轨迹通常是可靠的，不再重检。
    """
    if not analyses:
        return True
    if any(a["track_id"] < 10000 for a in analyses):
        return False
    if not decoded_frames:
        return False
    max_obs = max(a["frames_observed"] for a in analyses)
    return max_obs < max(8, 0.2 * n_frames)


def _decide(info, balls, analyses, cfg: Config):
    """由轨迹分析 + 球投票选出获胜者，返回 (votes, ball_span_px, winner, others, basis, amp_winner, main)。"""
    votes = ball_votes(info, balls, analyses)
    if len(balls) >= 2:
        bxs = [b[0] for b in balls.values()]
        bys = [b[1] for b in balls.values()]
        ball_span_px = float(np.hypot(max(bxs) - min(bxs), max(bys) - min(bys)))
    else:
        ball_span_px = 0.0
    winner, others, basis, amp_winner, main = pick_winner(
        analyses, info["n_frames"], votes, len(balls), info["height"],
        ball_span_px, cfg)
    return votes, ball_span_px, winner, others, basis, amp_winner, main


def process_video(model, det_model, video_path: Path, out_dir: Path,
                  cfg: Config = None, dataset: str = "", tag: str = ""):
    cfg = cfg or Config()
    info = track_video(model, video_path, cfg)
    balls = detect_ball(det_model, video_path, cfg)
    recovered = recover_ball_side(model, video_path, info, balls, cfg) if cfg.recover else 0
    merged = merge_fragments(info, cfg)

    analyses = _build_analyses(info, balls, cfg)

    # 远景兜底：全画面拿不到可靠轨迹时，把每帧切成四象限放大重检。
    # 仅在完全无轨迹时触发——若已有轨迹但选胜者逻辑拿不准（如远景多球员
    # 画面里幅度守卫误判），退回"未识别"比猜错人更安全。
    # 例外：全画面只剩 recover 造出的虚拟轨迹、且出镜帧数极低时，说明
    # 全画面跟踪实际没拿到人（如只解出 54/140 帧），仍应走四象限。
    quadrant_used = False
    if cfg.quadrant and _needs_quadrant(
            analyses, info["n_frames"], info.get("decoded_frames", 0)):
        info = track_video_tiled(model, video_path, cfg)
        merged = merge_fragments(info, cfg)
        balls = detect_ball_tiled(det_model, video_path, cfg)
        analyses = _build_analyses(info, balls, cfg)
        quadrant_used = bool(analyses)

    votes, ball_span_px, winner, others, basis, amp_winner, main = _decide(
        info, balls, analyses, cfg)

    stem = safe_stem(video_path)
    winner_bboxes, winner_anchor = [], None
    if winner:
        items = sorted(info["tracks"].get(winner["track_id"], []), key=lambda it: it[0])
        winner_bboxes = [[int(fi)] + [round(float(v), 1) for v in box]
                         for fi, _, box in items]
        if items:
            # 锚点取"完整在画面内、高度接近中位数"的帧，避免选中被裁切的特写
            hs = [it[2][3] - it[2][1] for it in items]
            med_h = float(np.median(hs))

            def anchor_key(it):
                x1, y1, x2, y2 = it[2]
                inside = (x1 > 2 and y1 > 2
                          and x2 < info["width"] - 2 and y2 < info["height"] - 2)
                return (not inside, abs((y2 - y1) - med_h))

            afi, _, abox = min(items, key=anchor_key)
            winner_anchor = {"frame": int(afi),
                             "bbox": [round(float(v), 1) for v in abox]}

    ballot = {a["track_id"]: votes.get(a["track_id"], 0) for a in main}
    total_votes = sum(ballot.values())

    result = {
        "video": video_path.name,
        "fps": info["fps"],
        "n_frames": info["n_frames"],
        "decoded_frames": info.get("decoded_frames"),
        "resolution": [info["width"], info["height"]],
        "tracks": [
            {k: v for k, v in a.items() if k != "speed_curve"} for a in analyses
        ],
        "track_ids": [a["track_id"] for a in analyses],
        "tracks_after_stitch": len(info["tracks"]),
        "stitch_merged": merged,
        "ball_visible_frames": len(balls),
        "ball_anchor_recovered": recovered,
        "ball_votes": votes,
        "winner_track_id": winner["track_id"] if winner else None,
        "winner_amplitude": winner["amplitude"] if winner else None,
        "winner_motion_score": winner.get("motion_score") if winner else None,
        "winner_ball_share": (round(ballot.get(winner["track_id"], 0) / total_votes, 3)
                              if winner and total_votes else None),
        "winner_anchor": winner_anchor,
        "winner_bboxes": winner_bboxes,
        "amplitude_winner_track_id": amp_winner["track_id"] if amp_winner else None,
        "amplitude_winner_amplitude": amp_winner["amplitude"] if amp_winner else None,
        "runner_up_track_id": others[0]["track_id"] if others else None,
        "runner_up_amplitude": others[0]["amplitude"] if others else None,
        "decision_basis": basis,
        "note": "",
        "quadrant_fallback": quadrant_used,
    }
    if len(main) >= 2:
        # 候选可能因球权补入第三人，比值只取幅度最高的两人
        amps = sorted((a["amplitude"] for a in main), reverse=True)[:2]
        result["amplitude_ratio"] = round(amps[0] / max(amps[1], 1e-6), 2)
    elif winner:
        result["note"] = "仅检测到一个有效人员"
    elif basis.startswith("弃权"):
        result["note"] = basis
    elif not analyses:
        result["note"] = "未检测到可靠人员轨迹"
    if quadrant_used:
        result["note"] = (result["note"] + " " if result["note"] else "") + "四象限远景兜底命中"

    conf, conf_level, conf_reason = confidence_of(winner, cfg)
    result["confidence"] = conf
    result["confidence_level"] = conf_level
    result["confidence_reason"] = conf_reason
    result["winner_ball_dist_med"] = winner.get("ball_dist_med") if winner else None
    result["dataset"] = dataset
    result["tag"] = tag
    result["config"] = asdict(cfg)

    best_frame, processed = None, info["n_frames"]
    if cfg.write_video:
        best_frame, processed = draw_annotated(
            video_path, info, analyses, winner, out_dir / f"{stem}_annotated.mp4",
            balls=balls, basis=basis)
        if best_frame is not None:
            cv2.imwrite(str(out_dir / f"{stem}_keyframe.jpg"), best_frame)
        plot_curves(analyses, winner, out_dir / f"{stem}_amplitude.png")
        result["annotated_video"] = f"{stem}_annotated.mp4"
        result["keyframe"] = f"{stem}_keyframe.jpg"
        result["amplitude_plot"] = f"{stem}_amplitude.png"
    result["processed_frames"] = processed

    (out_dir / f"{stem}_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result
