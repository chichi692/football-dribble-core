"""配置 dataclass —— 所有可调阈值集中在这里，便于用标注集扫参数。"""
from dataclasses import dataclass

from .constants import SCALE_BOX_RATIO


@dataclass
class Config:
    """所有可调阈值集中在这里，便于用标注集扫参数。"""

    # 检测与跟踪
    conf: float = 0.25
    iou: float = 0.6
    tracker: str = "bytetrack.yaml"
    ball_conf: float = 0.10
    # 候选过滤
    min_frames_abs: int = 8
    min_frames_ratio: float = 0.20
    scale_box_ratio: float = SCALE_BOX_RATIO
    # 完整候选要求人体框高不低于画面高度的该比例（远景镜头会自动退回宽松候选）
    min_box_height_ratio: float = 0.10
    # 球权：持球者得票占比达到该值即直接判定
    possession_threshold: float = 0.50
    # 置信度：置信度 = conf_ref_dist / 获胜者人球距离（身位），封顶 1.0
    conf_ref_dist: float = 1.5
    # 候选池
    main_candidates: int = 4
    # 球权证据：球可见帧数 >= max(ball_ok_min_frames, ball_ok_frame_ratio * n_frames)
    ball_ok_min_frames: int = 6
    ball_ok_frame_ratio: float = 0.15
    # 球票领先者与次领先者的占比差达到该值才视为"差距明确"
    ball_gap_clear: float = 0.05
    # 相对运动分支：球票占比低于该值的轨迹不参与竞争
    motion_min_ball_share: float = 0.10
    # 相对运动得分接近时，用球权领先者补充裁决
    motion_tie_delta: float = 0.10
    motion_tie_share: float = 0.40
    # 幅度守卫：球票高度集中且领先者不贴球时，才怀疑"防守者贴身"假象
    amp_guard_share: float = 0.75
    amp_guard_leader_dist: float = 0.8
    amp_guard_rival_amp_ratio: float = 1.2
    amp_guard_rival_dist_min: float = 0.3
    amp_guard_rival_dist_max: float = 5.0
    # 同步性守卫：球大幅运动而领先者几乎不动时，寻找更强替代者
    sync_guard_share: float = 0.90
    sync_ball_span_norm: float = 2.0
    sync_leader_span_ratio: float = 0.40
    sync_rival_span_ratio: float = 2.0
    sync_rival_scale_ratio: float = 1.5
    # 弃权门：唯一候选且缺乏球权证据、又离球较远时，宁可弃权
    abstain_single: bool = True
    abstain_min_vote_ratio: float = 0.50
    abstain_min_dist: float = 1.5
    # 轨迹拼接
    stitch: bool = True
    stitch_gap_sec: float = 0.8
    stitch_dist: float = 1.5
    stitch_size_min: float = 0.6
    stitch_size_max: float = 1.6
    # 球锚点局部重检
    recover: bool = True
    recover_ratio: float = 1.0
    recover_radius: int = 160
    recover_size: int = 640
    recover_conf: float = 0.25
    recover_min_share: float = 0.25
    recover_link_gap: int = 5
    recover_link_dist: float = 1.2
    # 远景兜底：全画面检不到人时，把每帧切成四块放大重检（救远景小人）
    quadrant: bool = True
    quadrant_overlap: float = 0.15
    quadrant_tile_width: int = 640
    # 输出
    write_video: bool = True
