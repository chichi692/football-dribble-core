"""足球过人动作分析：常量 + 小工具函数。

找出完成过人动作的球员（持球者）所需的 COCO 关键点定义、骨架连接、
远端关键点与阈值常量，以及脚点计算工具。
"""
import numpy as np



VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

# COCO 17 关键点
KP_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
SKELETON = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15),
    (12, 14), (14, 16), (0, 5), (0, 6),
]
# 肢体远端关键点（脚/膝/腕），过人动作的主要体现部位
DISTAL_KPS = [9, 10, 13, 14, 15, 16]
KP_CONF_THR = 0.30
# 躯干长度正常约为人体框高的 0.25-0.35 倍；低于该比例说明肩/髋关键点不可靠
SCALE_BOX_RATIO = 0.10



def foot_point(kp, box):
    """取人物与地面接触的点：双脚中点，不可见时退回框底中点。"""
    if kp[15, 2] > KP_CONF_THR and kp[16, 2] > KP_CONF_THR:
        return (kp[15, :2] + kp[16, :2]) / 2
    return np.array([(box[0] + box[2]) / 2, box[3]])
