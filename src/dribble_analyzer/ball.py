"""足球过人动作识别 - ball 模块。"""
from pathlib import Path

import cv2
import numpy as np

from .config import Config
from .constants import foot_point
from .track import _iou_nms, quadrant_boxes


def detect_ball(model_det, video_path: Path, cfg: Config):
    """检测足球（COCO sports ball），返回 frame_idx -> (cx, cy, conf)。

    主路径沿用逐帧 argmax：实测时序消歧会在多人同框时改变票分布，
    造成真实持球者被反超；四象限远景兜底仍使用时序轨迹择优。
    """
    balls = {}
    for fi, r in enumerate(model_det.predict(
            source=str(video_path), stream=True, conf=cfg.ball_conf,
            classes=[32], verbose=False)):
        if r.boxes is None or len(r.boxes) == 0:
            continue
        confs = r.boxes.conf.cpu().numpy()
        k = int(np.argmax(confs))
        x1, y1, x2, y2 = r.boxes.xyxy.cpu().numpy()[k]
        balls[fi] = ((x1 + x2) / 2, (y1 + y2) / 2, float(confs[k]))
    return balls


def _select_ball_trajectory(dets, max_link_dist: float = 45.0, max_gap: int = 40):
    """把所有球候选按时序连成轨迹，只返回最强一条的球位置序列。

    dets: [(fi, cx, cy, conf, w, h), ...]
    打分 = 置信度之和 × sqrt(轨迹长度)，连续稳定的真球轨迹会胜出，
    球鞋/广告板等局部误检形成的短轨迹被淘汰。
    """
    dets = sorted(dets, key=lambda c: c[0])
    trajs = []
    for c in dets:
        fi, cx, cy, conf, w, h = c
        best, bd = None, 1e9
        for t in trajs:
            lf, lx, ly = t["dets"][-1][:3]
            if fi - lf > max_gap:
                continue
            d = np.hypot(cx - lx, cy - ly)
            if d < bd:
                bd, best = d, t
        if best is not None and bd <= max_link_dist:
            best["dets"].append(c)
        else:
            trajs.append({"dets": [c]})
    for t in trajs:
        confs = np.array([d[3] for d in t["dets"]])
        t["score"] = float(confs.sum()) * np.sqrt(len(t["dets"]))
    if not trajs:
        return {}
    trajs.sort(key=lambda t: t["score"], reverse=True)
    balls = {}
    for c in trajs[0]["dets"]:
        fi = c[0]
        if fi not in balls or c[3] > balls[fi][2]:
            balls[fi] = (c[1], c[2], c[3])
    return balls


def detect_ball_tiled(model_det, video_path: Path, cfg: Config):
    """远景兜底的球检测：逐帧切四象限放大检测，再用时序轨迹择优去误检。

    远景下球只有几像素，整帧检测常把球员白鞋/广告牌误判成球；放大后真球检出更稳，
    但仍混入局部误检。_select_ball_trajectory 利用"真球是连续高置信轨迹"的先验
    只保留最强一条，返回 frame_idx -> (cx, cy, conf)。
    仅在四象限兜底路径（全画面检不到人）中调用。
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {}
    qboxes = None
    dets = []  # (fi, cx, cy, conf, w, h)
    fi = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if qboxes is None:
            H0, W0 = frame.shape[:2]
            qboxes = quadrant_boxes(W0, H0, cfg.quadrant_overlap)
        cs = []
        for (x1, y1, x2, y2) in qboxes:
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            k = cfg.quadrant_tile_width / crop.shape[1]
            small = cv2.resize(crop, (cfg.quadrant_tile_width, max(1, int(crop.shape[0] * k))))
            r = model_det.predict(small, conf=cfg.ball_conf, classes=[32],
                                  verbose=False, imgsz=cfg.quadrant_tile_width)[0]
            if r.boxes is None or len(r.boxes) == 0:
                continue
            b = r.boxes.xyxy.cpu().numpy() / k + np.array([x1, y1, x1, y1])
            c = r.boxes.conf.cpu().numpy()
            for i in range(len(b)):
                cs.append((fi, (b[i, 0] + b[i, 2]) / 2, (b[i, 1] + b[i, 3]) / 2,
                           float(c[i]), b[i, 2] - b[i, 0], b[i, 3] - b[i, 1]))
        if cs:
            boxes = np.array([(c[1] - c[4] / 2, c[2] - c[5] / 2,
                               c[1] + c[4] / 2, c[2] + c[5] / 2) for c in cs])
            scores = np.array([c[3] for c in cs])
            keep = _iou_nms(boxes, scores, 0.4)
            dets.extend(cs[i] for i in keep)
        fi += 1
    cap.release()
    return _select_ball_trajectory(dets)


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / area if area > 0 else 0.0


def recover_ball_side(model, video_path: Path, info, balls, cfg: Config):
    """球可见但球边没人时，裁切球周区域放大重检，补出球边的候选轨迹。

    全景机位下人物只有几十像素高，整帧推理时检不出来；放大局部后可恢复。
    只在"球边无人"的帧占比过高时启用，近景片段基本不触发。
    """
    frame_dets = info["frame_dets"]
    need = []
    for fi, (bx, by, _) in balls.items():
        near = False
        for _, kp, box in frame_dets.get(fi, []):
            fp = foot_point(kp, box)
            if np.hypot(bx - fp[0], by - fp[1]) / max(box[3] - box[1], 1.0) < cfg.recover_ratio:
                near = True
                break
        if not near:
            need.append(fi)
    if len(need) < max(8, int(cfg.recover_min_share * len(balls))):
        return 0

    need = set(need)
    cap = cv2.VideoCapture(str(video_path))
    rec, next_tid, fi = {}, 10000, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if fi in need:
            bx, by = int(balls[fi][0]), int(balls[fi][1])
            x1, y1 = max(0, bx - cfg.recover_radius), max(0, by - cfg.recover_radius)
            x2, y2 = min(info["width"], bx + cfg.recover_radius), min(info["height"], by + cfg.recover_radius)
            crop = frame[y1:y2, x1:x2]
            if crop.size:
                k = cfg.recover_size / crop.shape[1]
                small = cv2.resize(crop, (cfg.recover_size, max(1, int(crop.shape[0] * k))))
                r = model.predict(small, conf=cfg.recover_conf, classes=[0],
                                  verbose=False)[0]
                if r.boxes is not None and len(r.boxes):
                    boxes = r.boxes.xyxy.cpu().numpy() / k + np.array([x1, y1, x1, y1])
                    kps = r.keypoints.data.cpu().numpy().copy()
                    kps[:, :, :2] = kps[:, :, :2] / k + np.array([x1, y1])
                    fps = [foot_point(kps[i], boxes[i]) for i in range(len(boxes))]
                    j = int(np.argmin([np.hypot(bx - fps[i][0], by - fps[i][1])
                                       / max(boxes[i][3] - boxes[i][1], 1.0)
                                       for i in range(len(boxes))]))
                    box, kp = boxes[j], kps[j]
                    if not any(_iou(box, b) > 0.4 for _, _, b in frame_dets.get(fi, [])):
                        # 先尝试接回已有轨迹（全景镜头里同一人常被断续检出），
                        # 否则才新建合成轨迹，避免一个人被拆成多条互相竞争
                        link, link_d = None, cfg.recover_link_dist
                        for tid, items in info["tracks"].items():
                            if any(gfi == fi for gfi, _, _ in items):
                                continue
                            d = min((np.hypot(*(foot_point(gkp, gb) - fps[j]))
                                     / max(gb[3] - gb[1], 1.0)
                                     for gfi, gkp, gb in items
                                     if abs(gfi - fi) <= cfg.recover_link_gap), default=9.0)
                            if d < link_d:
                                link, link_d = tid, d
                        if link is not None:
                            info["tracks"][link].append((fi, kp, box))
                            frame_dets.setdefault(fi, []).append((link, kp, box))
                        else:
                            best, best_d = None, 1.5
                            for t, items in rec.items():
                                lfi, lkp, lb = items[-1]
                                if fi - lfi > 5:
                                    continue
                                d = np.hypot(*(foot_point(lkp, lb) - fps[j])) / max(box[3] - box[1], 1.0)
                                if d < best_d:
                                    best, best_d = t, d
                            if best is None:
                                best = next_tid
                                next_tid += 1
                                rec[best] = []
                            rec[best].append((fi, kp, box))
        fi += 1
    cap.release()

    added = 0
    for tid, items in rec.items():
        info["tracks"][tid] = items
        for it in items:
            frame_dets.setdefault(it[0], []).append((tid, it[1], it[2]))
        added += len(items)
    return added


def ball_votes(info, balls, analyses):
    """统计每帧距离足球最近的人，作为球权归属的辅助证据。"""
    votes = {a["track_id"]: 0 for a in analyses}
    scale_of = {a["track_id"]: a["scale_px"] for a in analyses}
    for fi, dets in info["frame_dets"].items():
        if fi not in balls:
            continue
        bx, by = balls[fi][:2]
        best, best_d = None, float("inf")
        for tid, kp, box in dets:
            if tid not in votes:
                continue
            fp = foot_point(kp, box)
            d = np.hypot(bx - fp[0], by - fp[1]) / max(scale_of[tid], 1.0)
            if d < best_d:
                best, best_d = tid, d
        if best is not None:
            votes[best] += 1
    return votes
