"""足球过人动作识别 - motion 模块。"""
import warnings

import numpy as np

from .config import Config
from .constants import KP_CONF_THR, DISTAL_KPS, foot_point


def fill_missing(series: np.ndarray) -> np.ndarray:
    """series: (T, K, 3)。按关键点随时间线性插值 xy（仅在有检测的帧段内）。"""
    T, K, _ = series.shape
    out = series.copy()
    for k in range(K):
        valid = np.where(~np.isnan(series[:, k, 0]))[0]
        if len(valid) < 2:
            continue
        xs = np.interp(np.arange(T), valid, series[valid, k, 0])
        ys = np.interp(np.arange(T), valid, series[valid, k, 1])
        out[:, k, 0] = xs
        out[:, k, 1] = ys
    return out


def _trimmed_mean(vals):
    if not vals:
        return 0.0
    arr = np.asarray(vals, dtype=float)
    k = max(1, int(round(len(arr) * 0.1)))
    if len(arr) > 2 * k:
        arr = np.sort(arr)[k:-k]
    return float(np.mean(arr))


def analyze_track(items, n_frames, balls=None, cfg: Config   = None):
    """计算单条轨迹的动作描述。

    绝对动作幅度（以髋部为原点、按躯干尺度归一化的关键点位移）仍是回退特征；
    另计算相对运动特征：人球距离的逐帧变化量、肩线朝向的逐帧转角。
    """
    cfg = cfg or Config  ()
    series = np.full((n_frames, 17, 3), np.nan, dtype=np.float64)
    box_h = np.full(n_frames, np.nan)
    frames = []
    for fi, kp, box in items:
        if fi >= n_frames:
            continue
        series[fi] = kp
        box_h[fi] = max(box[3] - box[1], 1.0)
        frames.append(fi)
    if not frames:
        return None
    f0, f1 = min(frames), max(frames)
    present = np.zeros(n_frames, dtype=bool)
    present[frames] = True

    filled = fill_missing(series)

    # 躯干尺度：肩中点到髋中点的距离
    shoulder = (filled[:, 5, :2] + filled[:, 6, :2]) / 2
    hip = (filled[:, 11, :2] + filled[:, 12, :2]) / 2
    torso = np.linalg.norm(shoulder - hip, axis=1)
    torso_valid = torso[np.isfinite(torso) & (torso > 1)]
    hb = box_h[np.isfinite(box_h)]
    box_h_med = float(np.median(hb)) if len(hb) else np.nan
    scale = float(np.median(torso_valid)) if len(torso_valid) > 0 else np.nan
    # 躯干长度与框高比例异常时，说明肩/髋点被误检或插值带偏，
    # 直接用它归一化会把幅度放大一个数量级，因此退回框高估算
    if not np.isfinite(scale) or scale < cfg.scale_box_ratio * box_h_med:
        scale = box_h_med / 2.8 if np.isfinite(box_h_med) else np.nan
    if not np.isfinite(scale) or scale < 2:
        return None

    # 相对髋部中心的姿态坐标
    rel = filled[:, :, :2] - hip[:, None, :]

    # 人体在画面中的运动量：box_center 的跨度（max-min）。
    # 特意用跨度而非相邻帧位移和——后者对检测框抖动极敏感：站桩人 + YOLO 框
    # 每帧抖动几 px，100 帧累积下来 travel 会和真实移动一样大，无法区分。
    # 跨度只反映真实位移范围，对抖动鲁棒。用于"球人运动同步性"校验：
    # 球大幅运动但 leader 几乎不动时，leader 是站在球边的人而非带球者。
    bc_list = [(fi, (box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
               for fi, kp, box in items if fi < n_frames]
    if len(bc_list) >= 2:
        xs = [c[1] for c in bc_list]
        ys = [c[2] for c in bc_list]
        span_px = float(np.hypot(max(xs) - min(xs), max(ys) - min(ys)))
    else:
        span_px = 0.0
    span_norm = span_px / max(box_h_med, 1.0)  # 归一化为"身位数"

    # 轻度时间平滑，抑制关键点抖动（真实动作是平滑的，抖动是高频噪声）
    rel_smooth = rel.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for f in range(f0, f1 + 1):
            lo, hi = max(f0, f - 1), min(f1, f + 1)
            rel_smooth[f] = np.nanmean(rel[lo:hi + 1], axis=0)

    visible_counts = (series[:, :, 2] > KP_CONF_THR).sum(axis=1)
    median_visible = float(np.median(visible_counts[present])) if present.any() else 0.0
    shoulder_vis = ((series[:, 5, 2] > KP_CONF_THR) & (series[:, 6, 2] > KP_CONF_THR)) & present
    shoulder_ratio = float(shoulder_vis.sum() / max(1, present.sum()))

    speeds_full, speeds_distal, speed_frames = [], [], []
    for f in range(f0 + 1, f1 + 1):
        if not present[f - 1] or not present[f]:
            continue
        # 前后两帧都有可靠检测的关键点才参与
        valid = (series[f - 1, :, 2] > KP_CONF_THR) & (series[f, :, 2] > KP_CONF_THR)
        valid &= np.isfinite(rel[f - 1, :, 0]) & np.isfinite(rel[f, :, 0])
        if valid.sum() >= 5:
            d = np.linalg.norm(rel_smooth[f] - rel_smooth[f - 1], axis=1)
            speeds_full.append(float(np.mean(d[valid]) / scale))
            speed_frames.append(f)
            vm = valid.copy()
            vm[:] = False
            vm[DISTAL_KPS] = valid[DISTAL_KPS]
            if vm.sum() >= 2:
                speeds_distal.append(float(np.mean(d[vm]) / scale))

    if not speeds_full:
        return None

    speeds = np.array(speeds_full)
    # 修剪均值，抑制跟踪抖动/误匹配造成的尖峰
    k = max(1, int(round(len(speeds) * 0.1)))
    if len(speeds) > 2 * k:
        speeds_trim = np.sort(speeds)[k:-k]
    else:
        speeds_trim = speeds
    amplitude = float(np.mean(speeds_trim))

    # --- 相对运动特征 ---
    # 1) 人球距离及其逐帧变化：持球做动作时球被反复拨动，距离会高频小幅变化
    foot_xy = np.full((n_frames, 2), np.nan)
    for fi, kp, box in items:
        if fi < n_frames:
            foot_xy[fi] = foot_point(kp, box)
    ball_dist = {}
    for f in range(f0, f1 + 1):
        if balls and f in balls and present[f] and np.isfinite(foot_xy[f, 0]):
            bx, by = balls[f][0], balls[f][1]
            ball_dist[f] = float(np.hypot(bx - foot_xy[f, 0], by - foot_xy[f, 1]) / scale)
    bframes = sorted(ball_dist)
    dchange = [abs(ball_dist[f] - ball_dist[f - 1])
               for f in bframes if f - 1 in ball_dist]
    ball_dist_change = _trimmed_mean(dchange)
    ball_dist_med = float(np.median(list(ball_dist.values()))) if ball_dist else 0.0

    # 2) 肩线方向角（正面朝向的左右轴），逐帧转角反映转身/变向幅度
    shoulder_vec = filled[:, 6, :2] - filled[:, 5, :2]
    both_sh = (series[:, 5, 2] > KP_CONF_THR) & (series[:, 6, 2] > KP_CONF_THR)
    turns = []
    for f in range(f0 + 1, f1 + 1):
        if not present[f - 1] or not present[f] or not both_sh[f - 1] or not both_sh[f]:
            continue
        a0 = np.arctan2(shoulder_vec[f - 1, 1], shoulder_vec[f - 1, 0])
        a1 = np.arctan2(shoulder_vec[f, 1], shoulder_vec[f, 0])
        d = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
        turns.append(abs(np.degrees(d)))
    facing_turn_deg = _trimmed_mean(turns)

    return {
        "track_id": None,
        "frames_observed": int(present.sum()),
        "coverage": float(present.sum() / max(1, n_frames)),
        "scale_px": scale,
        "median_box_h": float(np.nanmedian(box_h)) if np.isfinite(box_h).any() else 0.0,
        "median_visible_kps": median_visible,
        "shoulder_visible_ratio": shoulder_ratio,
        "amplitude": amplitude,
        "amplitude_distal": float(np.mean(speeds_distal)) if speeds_distal else 0.0,
        "ball_dist_med": round(ball_dist_med, 3),
        "ball_dist_change": round(ball_dist_change, 4),
        "facing_turn_deg": round(facing_turn_deg, 2),
        "peak_speed": float(np.max(speeds)),
        "span_px": round(span_px, 1),
        "span_norm": round(span_norm, 3),
        "speed_curve": speeds.tolist(),
        "speed_frames": speed_frames,
        "speed_start_frame": f0 + 1,
    }


def scale_plausible(a, cfg: Config   = None, min_px=20.0) -> bool:
    """尺度是否可信：既要够大，也要与框高成合理比例，防止归一化失效。"""
    cfg = cfg or Config  ()
    return (a["scale_px"] >= min_px
            and a["scale_px"] >= cfg.scale_box_ratio * a["median_box_h"])


def _minmax_one(v, lo, hi):
    if hi - lo < 1e-9:
        return 0.5
    return (v - lo) / (hi - lo)


def _minmax(vals):
    lo, hi = min(vals), max(vals)
    return [_minmax_one(v, lo, hi) for v in vals]


def assign_motion_scores(main):
    """在候选集合内归一化相对运动特征，合成 0-1 的 motion_score。

    motion_score = 0.5 * 持球贴近度 + 0.25 * 人球距离变化 + 0.25 * 转身角
    """
    if len(main) < 2:
        for a in main:
            a["motion_score"] = 0.0
        return
    valid_d = [a["ball_dist_med"] for a in main if a.get("ball_dist_med", 0) > 0]
    if len(valid_d) >= 2:
        dlo, dhi = min(valid_d), max(valid_d)
        close = [0.0 if a.get("ball_dist_med", 0) <= 0 else
                 (1 - _minmax_one(a["ball_dist_med"], dlo, dhi)) for a in main]
    elif len(valid_d) == 1:
        close = [1.0 if a.get("ball_dist_med", 0) > 0 else 0.0 for a in main]
    else:
        close = [0.0] * len(main)
    bd = _minmax([a.get("ball_dist_change", 0.0) for a in main])
    ft = _minmax([a.get("facing_turn_deg", 0.0) for a in main])
    for a, c, x, y in zip(main, close, bd, ft):
        a["motion_score"] = round(0.5 * c + 0.25 * x + 0.25 * y, 4)


def pick_winner(analyses, n_frames, votes=None, ball_frames=0, frame_h=0,
                ball_span_px=0.0, cfg: Config = None):
    """选出完成过人动作的一人。

    主判据是球权（谁是持球者），动作幅度只作辅助与回退：
    1) 球权证据可靠（球可见帧足够且持球者得票占比 >= possession_threshold）时选持球者；
    2) 否则用相对运动特征（人球距离变化 + 转身角）比较；
    3) 相对特征也分不出（如无球、都只有跑动）时，退回绝对动作幅度。

    ball_span_px：球在画面中的运动跨度（max-min，像素），用于"球人运动同步性"
    校验——球大幅运动但 leader 几乎不动时，leader 是站在球边的人而非带球者。
    """
    cfg = cfg or Config()
    votes = votes or {}
    min_frames_abs = cfg.min_frames_abs
    min_frames_ratio = max(0, int(round(n_frames * cfg.min_frames_ratio)))

    # 球票前 2 名（含并列）的 ID，用于 complete 阶段放宽 shoulder 要求。
    # 只放宽 ball_top 不够（otkH8z5orDw seg04 里 ID24 球票 4 票和 ID2 并列
    # 第 2，但 sorted[:2] 只取了 {22, 2}，ID24 shoulder=0.43 还是卡在 0.5）
    ball_top2 = set()
    if votes:
        sorted_keys = sorted(votes.keys(), key=lambda k: -votes[k])
        top2_val = votes[sorted_keys[0]]
        if len(sorted_keys) >= 2:
            top2_val = votes[sorted_keys[1]]
        # 所有票数 ≥ top2_val 的都纳入（含并列）
        ball_top2 = {k for k, v in votes.items() if v >= top2_val}

    def complete(a):
        # 球票前 2 名 shoulder 阈值降到 0.3，kps 阈值降到 5（和 sane 同）：
        # 侧身/转身做动作的人，shoulder_visible_ratio 会降到 0.5 以下，
        # 同时关键点可见数也可能偏低（动作幅度大导致 YOLO pose 丢点）
        # 但球权证据支持它，放宽后让真正持球者进 complete_valid
        if a["track_id"] in ball_top2:
            shoulder_thr = 0.3
            kps_thr = 5
        else:
            shoulder_thr = 0.5
            kps_thr = 10
        return (a["median_visible_kps"] >= kps_thr
                and a["shoulder_visible_ratio"] >= shoulder_thr
                and scale_plausible(a, cfg, 25.0)
                and (frame_h <= 0 or a["median_box_h"] >= cfg.min_box_height_ratio * frame_h))

    # ---- sane 过滤 ----
    # recover 球锚重建的虚拟轨迹（track_id >= 10000）只要求 min_frames_abs，
    # 不受 min_frames_ratio 约束——它们不是原始跟踪器产出的完整轨迹，
    # 帧数少但 ball_dist 近、amplitude 大，是真正持球者的关键证据；
    # 否则 otkH8z5orDw seg2 里 amplitude=0.11 的虚拟轨迹全被刷掉，
    # 只剩 ball_dist=14.7 的场边人被选成 winner。
    def _min_frames_for(a):
        if a["track_id"] is not None and a["track_id"] >= 10000:
            return min_frames_abs
        return max(min_frames_abs, min_frames_ratio)

    sane = [a for a in analyses
            if a["frames_observed"] >= _min_frames_for(a)
            and a["median_visible_kps"] >= 5
            and scale_plausible(a, cfg)]
    if not sane:
        sane = [a for a in analyses if a["frames_observed"] >= 3]
    complete_valid = [a for a in sane if complete(a)]

    valid = complete_valid if complete_valid else sane
    # valid 排序：frames_observed 降序为主，amplitude 降序为辅。
    # 这样 amplitude 大但 frames 稍少的 track（比如 otkH8z5orDw seg05 的 ID5
    # amplitude=0.0618 最大但 frames=47 排第 3）能被拉进候选池。
    valid = sorted(valid,
                   key=lambda a: (a["frames_observed"], a["amplitude"]),
                   reverse=True)
    # main 扩大到 4 条（原 2 条）：让真正做动作但出场帧稍少的 track 有机会
    # 参与 motion_score 竞争。main=4 配合 valid 排序里的 amplitude 降序，
    # 把"动作幅度大"这个信号抬进到候选池的入口。
    main = valid[:cfg.main_candidates] if len(valid) >= cfg.main_candidates else valid
    if not main:
        return None, [], "", None, []

    # 球权指向的人要进入候选：
    # 1) 出场帧数可能排不进 main 前 4
    # 2) 侧身做动作时 shoulder_visible_ratio 低，被 complete() 刷掉
    # 3) recover 虚拟轨迹不在 main 里但 ball_dist 极近
    # 补位范围扩大到 sane，不只看 complete_valid；
    # 直接复用上面 complete() 里算好的 ball_top2（球票前 2 名）
    top2_vote_ids = ball_top2 if ball_top2 else (
        set(votes.keys()) if votes else set()
    )

    existing_ids = {a["track_id"] for a in main}
    if sane and top2_vote_ids:
        for tid in top2_vote_ids:
            if tid in existing_ids:
                continue
            extra = next((a for a in sane if a["track_id"] == tid), None)
            if extra is not None:
                main = main + [extra]
                existing_ids.add(tid)

    assign_motion_scores(main)
    amp_winner = max(main, key=lambda a: a["amplitude"])

    ballot = {a["track_id"]: votes.get(a["track_id"], 0) for a in main}
    total = sum(ballot.values())
    leader, share = None, 0.0
    if total > 0:
        leader = max(ballot, key=ballot.get)
        share = ballot[leader] / total
    ball_ok = (ball_frames >= max(cfg.ball_ok_min_frames,
                                  cfg.ball_ok_frame_ratio * n_frames)
               and total > 0)

    # leader 对 runner_up 的球票差距（share 差）。差距太小视为 tie，
    # 球票平分或接近平分时，相对运动特征（人球距离变化 / 转身角）更可靠，
    # 让 motion_score 来裁决；例如 A4ag seg1 里 ID3:22 vs ID1:20 刚好 50%，
    # 但 ID1 才是真正持球转身的人。
    gap = 0.0
    if total > 0 and len(ballot) >= 2:
        sorted_votes = sorted(ballot.values(), reverse=True)
        gap = (sorted_votes[0] - sorted_votes[1]) / total

    if len(main) == 1:
        cand = main[0]
        if cfg.abstain_single:
            # 唯一候选不等于"确定存在过人"：若它只解释了少数球可见帧，
            # 且自身离球超过 abstain_min_dist 身位，说明球权证据并不支持它，
            # 此时弃权比硬选一个站桩/过路人更安全。
            votes_c = ballot.get(cand["track_id"], 0)
            vote_ratio = votes_c / max(1, ball_frames)
            dist_c = cand.get("ball_dist_med", 0.0) or 0.0
            if (dist_c > cfg.abstain_min_dist
                    and vote_ratio < cfg.abstain_min_vote_ratio):
                return None, [], "弃权（唯一候选缺乏球权证据）", amp_winner, main
        winner, basis = cand, "唯一候选"
    elif ball_ok and share >= cfg.possession_threshold and gap >= cfg.ball_gap_clear:
        # ---- amplitude 守卫：防止"防守者贴身"场景下球权判据选错 ----
        # 防守者贴身时 ball_votes 100% 集中在防守者，但真正持球者 amplitude 更大。
        # 典型例子：otkH8z5orDw seg05 里 ID1（ball_dist=1.33，球票 96%，amplitude=0.043）
        # vs ID5（ball_dist=3.06，球票 6%，amplitude=0.062 —— ID5 才是持球者）
        # 注：不做"ball_dist 极端小"守卫——真持球者带球时 ball_dist 也会很小，
        # 无法从 amplitude/ball_dist 组合区分"贴球摆姿势"和"真带球"。
        _leader_track = next((a for a in main if a["track_id"] == leader), None)
        _skip_ball = False
        _skip_reason = ""
        if _leader_track is not None and len(main) >= 3:
            _ld_amp = _leader_track["amplitude"]
            _amp_sorted = sorted(main, key=lambda a: a["amplitude"], reverse=True)
            _leader_rank = next(i for i, a in enumerate(_amp_sorted)
                                if a["track_id"] == _leader_track["track_id"])
            # 守卫仅在"防守者贴身"假象可能成立时启用，两个前提缺一不可：
            #   1) share ≥ 0.75：球票高度集中才可能是被防守者吸走；票分散
            #      （如 roulette#4 share=0.51）说明多人争抢，不该推翻球权。
            #   2) leader 不贴球（ball_dist_med ≥ 0.8 身位）：球就在脚下的
            #      leader 是真持球者（roulette#17 dist=0.47、elastico#1
            #      dist=0.21），不能仅因对手动作幅度大就降级。
            # 唯一需要换人的正例 elastico seg05：share=0.81、leader dist=1.33，
            # 两个前提都满足；上述三个误降级案例均被此前提拦下。
            _ld_dist = _leader_track.get("ball_dist_med") or 0.0
            if (share >= cfg.amp_guard_share
                    and _ld_dist >= cfg.amp_guard_leader_dist
                    and _leader_rank > 0):
                _top_amp = _amp_sorted[0]["amplitude"]
                _has_big_rival = any(
                    a["amplitude"] >= _ld_amp * cfg.amp_guard_rival_amp_ratio
                    and (cfg.amp_guard_rival_dist_min
                         <= a.get("ball_dist_med", 0)
                         <= cfg.amp_guard_rival_dist_max)
                    and a["track_id"] != _leader_track["track_id"]
                    for a in main
                )
                if _has_big_rival and _top_amp > _ld_amp:
                    _skip_ball = True
                    _skip_reason = "球权领先后者 amplitude 非最大"
        # ---- 球人运动同步性校验 ----
        # "球动人不动"有两种形态，不能仅凭此否决 leader：
        #   A. 人站着用脚拨球（油炸丸子/原地牛尾巴）—— 合法持球，leader 正确；
        #   B. 球滚过站桩人脚边（otkH8z5orDw seg04）—— leader 是假持球者，
        #      真正带球的人在别处大幅移动（ID24），但因 YOLO 丢点（kps=5,
        #      shoulder=0.43）foot_point 退化、球票只有 3%，球票 97% 全给站桩 ID22。
        # 区分关键：是否存在一个"更强的替代持球者"——移动量是 leader 的 2 倍以上
        # （span_norm ≥ 2×）、是近景主角（scale_px ≥ 1.5×）、且在场上
        # （ball_dist 适中）。只有 B 才有这种替代者；A（原地拨球）没有。
        # 触发前提仍是 share≥0.9 且球跨度大、leader 几乎不动，避免在普通片段乱找。
        _sync_rival = None
        # 与 amplitude 守卫同理：leader 贴球（dist<0.8 身位）时球就在其脚下，
        # 是真持球者，不能用"同步性"推翻。反例 elastico#13：leader ID22
        # （票120、dist=0.637）是真持球者，原守卫却换成场边人 ID24。
        _ld_dist_sync = _leader_track.get("ball_dist_med") or 0.0 if _leader_track is not None else 0.0
        if (not _skip_ball and _leader_track is not None
                and share >= cfg.sync_guard_share and ball_span_px > 0
                and _ld_dist_sync >= cfg.amp_guard_leader_dist):
            _ld_scale = max(_leader_track.get("scale_px", 0.0), 1.0)
            _ball_span_norm = ball_span_px / _ld_scale
            _ld_span_norm = _leader_track.get("span_norm", 0.0)
            if (_ball_span_norm > cfg.sync_ball_span_norm
                    and _ld_span_norm
                    < _ball_span_norm * cfg.sync_leader_span_ratio):
                for a in main:
                    if a["track_id"] == _leader_track["track_id"]:
                        continue
                    _bd = a.get("ball_dist_med", 0)
                    if not (cfg.amp_guard_rival_dist_min <= _bd
                            <= cfg.amp_guard_rival_dist_max):
                        continue
                    if (a.get("span_norm", 0.0)
                            >= _ld_span_norm * cfg.sync_rival_span_ratio
                            and a.get("scale_px", 0.0)
                            >= _ld_scale * cfg.sync_rival_scale_ratio):
                        _sync_rival = a
                        break
                if _sync_rival is not None:
                    _skip_ball = True
                    _skip_reason = (
                        f"球人运动不同步（球跨度 {_ball_span_norm:.1f} 身位，"
                        f"leader 仅 {_ld_span_norm:.1f}），存在更强替代者")
        if _skip_ball:
            # 不同步守卫：直接选找到的更强替代者；
            # amplitude 守卫（_sync_rival 为 None）：退回 motion_score。
            winner = (_sync_rival if _sync_rival is not None
                      else max(main, key=lambda a: (a["motion_score"], a["amplitude"])))
            basis = f"相对运动（球权守卫: {_skip_reason}）"
        else:
            winner = _leader_track
            basis = "球权归属（持球者）"
    elif len({a["motion_score"] for a in main}) > 1:
        # 球票几乎为零的轨迹不参与相对运动竞争：倒地/滑铲者的转身角和
        # 人球距离变化天然很大（摔倒导致），但球权证据表明其并非持球者。
        # 反例 roulette#6：倒地者 ID18（1 票、dist=3.6、turn=22.5°）
        # ms=0.761 压过真持球者 ID1（20 票、dist=2.3、ms=0.632）；
        # 过滤后 ID1 胜出，且 |Δms|=0.204>0.10 不会被辅助判定翻回。
        # 对照 stepover oxIf（winner=13 正确）：13/1/2 票均超阈值，结果不变。
        pool = main
        if ball_ok and total > 0:
            _thr = max(2, cfg.motion_min_ball_share * total)
            _inv = [a for a in main if ballot.get(a["track_id"], 0) >= _thr]
            if _inv:
                pool = _inv
        winner = max(pool, key=lambda a: (a["motion_score"], a["amplitude"]))
        basis = "相对运动（人球距离变化/转身角）"
        # 运动得分接近时，用球权领先者做补充裁决
        lead = next((a for a in main if a["track_id"] == leader), None)
        if (ball_ok and lead is not None and lead is not winner
                and share >= cfg.motion_tie_share
                and abs(lead["motion_score"] - winner["motion_score"])
                <= cfg.motion_tie_delta):
            winner, basis = lead, "球权归属（辅助判定）"
    else:
        winner, basis = amp_winner, "动作幅度（回退）"

    others = sorted((a for a in main if a is not winner),
                    key=lambda a: (a["motion_score"], a["amplitude"]), reverse=True)
    return winner, others, basis, amp_winner, main
