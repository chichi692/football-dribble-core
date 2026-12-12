"""足球过人动作识别 - track 模块。"""
from pathlib import Path

import cv2
import numpy as np

from .config import Config
from .constants import VIDEO_EXTS, foot_point


def list_videos(src: Path):
    if src.is_file():
        return [src]
    return sorted(p for p in src.rglob("*") if p.suffix.lower() in VIDEO_EXTS)


def _count_frames(video_path: Path) -> int:
    """逐帧 grab 统计真实可解码帧数（只解复用，不解码，开销远小于读帧）。"""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n


def track_video(model, video_path: Path, cfg: Config):
    """第一遍：跟踪，返回逐帧检测结果与总帧数。"""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    frame_dets = {}  # frame_idx -> [(tid, kpts(17,3), box(4))]
    tracks = {}      # tid -> [(frame_idx, kpts, box)]

    results = model.track(
        source=str(video_path), stream=True, persist=False,
        tracker=cfg.tracker, conf=cfg.conf, iou=cfg.iou,
        classes=[0], verbose=False,
    )
    for fi, r in enumerate(results):
        if r.boxes is None or r.boxes.id is None or len(r.boxes) == 0:
            continue
        ids = r.boxes.id.int().cpu().tolist()
        kpts_all = r.keypoints.data.cpu().numpy() if r.keypoints is not None else None
        boxes = r.boxes.xyxy.cpu().numpy()
        dets = []
        for j, tid in enumerate(ids):
            kp = kpts_all[j] if kpts_all is not None else np.full((17, 3), np.nan)
            dets.append((tid, kp, boxes[j]))
            tracks.setdefault(tid, []).append((fi, kp, boxes[j]))
        frame_dets[fi] = dets

    decoded = (max(frame_dets) + 1) if frame_dets else 0
    # 容器帧数与跟踪解码帧数都可能失真：前者在部分重封装 mp4 上明显偏大，
    # 后者在个别文件上会提前截断（如只解出 2 帧）。两者差异明显时，
    # 用 grab 计数取真实长度，避免覆盖率、ball_ok、min_frames_ratio
    # 建立在错误的总帧数上且无任何提示。
    n_frames = decoded
    # 只在解码严重截断时（如只解出 2/121 帧）才用 grab 重新计数。
    # 常规片段沿用解码帧数，避免 grab 与解码器计数不一致时改动既有结果。
    if cap_frames > 0 and decoded < max(10, 0.5 * cap_frames):
        counted = _count_frames(video_path)
        if counted > decoded:
            n_frames = counted
            print(f"    [!] 跟踪只解码 {decoded}/{counted} 帧: "
                  f"{video_path.name}")
    if w <= 0 or h <= 0:
        cap = cv2.VideoCapture(str(video_path))
        ok, fr = cap.read()
        if ok:
            h, w = fr.shape[:2]
        cap.release()
    return {
        "fps": fps, "n_frames": n_frames, "decoded_frames": decoded,
        "width": w, "height": h,
        "frame_dets": frame_dets, "tracks": tracks,
    }


def _iou_nms(boxes, scores, thr):
    """对 (x1,y1,x2,y2) 做单类 IoU NMS，返回保留索引。"""
    if len(boxes) == 0:
        return np.array([], dtype=int)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_j = (boxes[order[1:], 2] - boxes[order[1:], 0]) * (
            boxes[order[1:], 3] - boxes[order[1:], 1]
        )
        iou = inter / (area_i + area_j - inter + 1e-9)
        order = order[1:][iou <= thr]
    return np.array(keep, dtype=int)


def quadrant_boxes(W: int, H: int, overlap: float = 0.15):
    """把画面切成 4 个带重叠的象限，返回 [(x1,y1,x2,y2), ...]（全画面坐标）。"""
    qw, qh = W // 2, H // 2
    ox, oy = int(qw * overlap), int(qh * overlap)
    return [
        (0, 0, qw + ox, qh + oy),
        (qw - ox, 0, W, qh + oy),
        (0, qh - oy, qw + ox, H),
        (qw - ox, qh - oy, W, H),
    ]


def _quadrant_detect_frame(model, frame, W, H, cfg):
    """把一帧切成 4 象限（带重叠）、放大后逐块跑姿态检测，再映射回全画面坐标并去重。

    返回 (boxes Nx4, confs N, kps Nx17x3)。
    """
    from ultralytics.engine.results import Boxes  # noqa: F401  (仅确保可导入)

    tile_w = cfg.quadrant_tile_width
    all_box, all_conf, all_kp = [], [], []
    for (x1, y1, x2, y2) in quadrant_boxes(W, H, cfg.quadrant_overlap):
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        k = tile_w / crop.shape[1]
        small = cv2.resize(crop, (tile_w, max(1, int(crop.shape[0] * k))))
        r = model.predict(small, conf=cfg.conf, classes=[0], verbose=False, imgsz=tile_w)[0]
        if r.boxes is None or len(r.boxes) == 0:
            continue
        b = r.boxes.xyxy.cpu().numpy() / k + np.array([x1, y1, x1, y1])
        c = r.boxes.conf.cpu().numpy()
        all_box.append(b)
        all_conf.append(c)
        if r.keypoints is not None:
            kp = r.keypoints.data.cpu().numpy().copy()
            kp[:, :, :2] = kp[:, :, :2] / k + np.array([x1, y1])
            all_kp.append(kp)
        else:
            all_kp.append(np.full((len(b), 17, 3), np.nan))
    if not all_box:
        return (np.zeros((0, 4)), np.zeros((0,)), np.zeros((0, 17, 3)))
    box = np.concatenate(all_box)
    conf = np.concatenate(all_conf)
    kp = np.concatenate(all_kp)
    keep = _iou_nms(box, conf, cfg.iou)
    return box[keep], conf[keep], kp[keep]


def track_video_tiled(model, video_path: Path, cfg: Config):
    """远景兜底跟踪：逐帧切成 4 象限放大检测，合并后用手动 ByteTrack 关联 ID。

    返回与 track_video 相同结构的 info 字典，下游 merge/analyze/vote 无需改动。
    仅在全画面 track_video 拿不到可靠轨迹时由 pipeline 调用。
    """
    from types import SimpleNamespace
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers import BYTETracker

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    args = SimpleNamespace(
        track_high_thresh=cfg.conf,
        track_low_thresh=max(0.05, cfg.conf * 0.5),
        new_track_thresh=cfg.conf,
        track_buffer=30,
        match_thresh=0.8,
        fuse_score=True,
    )
    tracker = BYTETracker(args)

    frame_dets = {}
    tracks = {}
    n_frames = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        fi = n_frames
        n_frames += 1
        if W <= 0 or H <= 0:
            H, W = frame.shape[:2]
        box, conf, kp = _quadrant_detect_frame(model, frame, W, H, cfg)
        if len(box) == 0:
            continue
        arr = np.concatenate([box, conf[:, None], np.zeros((len(box), 1))], axis=1)  # N,6: xyxy,conf,cls
        boxes_obj = Boxes(arr, orig_shape=(H, W))
        out = tracker.update(boxes_obj, frame)  # N,8: x1,y1,x2,y2,id,score,cls,idx
        dets = []
        for row in out:
            tid = int(row[4])
            idx = int(row[7])
            if 0 <= idx < len(kp):
                k = kp[idx]
            else:
                k = np.full((17, 3), np.nan)
            b = np.array([row[0], row[1], row[2], row[3]], dtype=float)
            dets.append((tid, k, b))
            tracks.setdefault(tid, []).append((fi, k, b))
        if dets:
            frame_dets[fi] = dets
    cap.release()

    if n_frames == 0:
        n_frames = (max(frame_dets) + 1) if frame_dets else 0
    return {
        "fps": fps, "n_frames": n_frames, "width": W, "height": H,
        "frame_dets": frame_dets, "tracks": tracks,
    }



def merge_fragments(info, cfg: Config):
    """拼接同一人在时间上断开的碎片轨迹，缓解短轨迹问题。

    合并条件：两段帧区间不重叠（同帧同时出现视为两个人）、间隔不超过
    stitch_gap、边界脚点距离在 stitch_dist 个身高内、中位框高比在允许区间。
    每轮取距离最小的一对合并，直到没有可合并的配对。
    """
    tracks = info["tracks"]
    if not cfg.stitch or len(tracks) < 2:
        return 0
    max_gap = max(3, int(round(cfg.stitch_gap_sec * (info["fps"] or 25.0))))

    def median_h(items):
        hs = [it[2][3] - it[2][1] for it in items]
        return float(np.median(hs)) if hs else 0.0

    merges = 0
    while True:
        ids = list(tracks)
        ordered = {t: sorted(tracks[t], key=lambda it: it[0]) for t in ids}
        heights = {t: median_h(ordered[t]) for t in ids}
        best = None
        for i, a in enumerate(ids):
            fa = {it[0] for it in ordered[a]}
            for b in ids[i + 1:]:
                if any(it[0] in fa for it in ordered[b]):
                    continue
                if ordered[a][-1][0] < ordered[b][0][0]:
                    src, dst = a, b
                else:
                    src, dst = b, a
                gap = ordered[dst][0][0] - ordered[src][-1][0]
                if gap <= 0 or gap > max_gap:
                    continue
                ha, hb = heights[src], heights[dst]
                if ha <= 0 or hb <= 0:
                    continue
                if not (cfg.stitch_size_min <= hb / ha <= cfg.stitch_size_max):
                    continue
                p_src = foot_point(ordered[src][-1][1], ordered[src][-1][2])
                p_dst = foot_point(ordered[dst][0][1], ordered[dst][0][2])
                d = float(np.hypot(*(p_src - p_dst)) / max(0.5 * (ha + hb), 1.0))
                if d > cfg.stitch_dist:
                    continue
                if best is None or d < best[0]:
                    best = (d, src, dst)
        if best is None:
            break
        _, src, dst = best
        tracks[dst].extend(tracks.pop(src))
        tracks[dst].sort(key=lambda it: it[0])
        for dets in info["frame_dets"].values():
            for k in range(len(dets)):
                if dets[k][0] == src:
                    dets[k] = (dst, dets[k][1], dets[k][2])
        merges += 1
    return merges
