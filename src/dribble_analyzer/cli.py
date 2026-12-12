"""足球过人动作识别 - CLI 入口。"""
import argparse
import csv
import datetime
import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path

from ultralytics import YOLO

from .config import Config
from .constants import SCALE_BOX_RATIO
from .pipeline import process_video
from .track import list_videos

ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = ROOT / "models"
RUNS_DIR = ROOT / "runs"
_SRC_DIR = ROOT / "src"


def _slug(s: str) -> str:
    """把数据集名/标签转成安全的路径片段（保留中文，去掉危险字符）。"""
    if not s:
        return "run"
    s = str(s).strip()
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", s)
    s = re.sub(r"\s+", "_", s)
    return s.strip("._") or "run"


def _code_sha256() -> str:
    """对 src/ 下所有源码取指纹，无 git 时也能标识代码版本。"""
    h = hashlib.sha256()
    for p in sorted(_SRC_DIR.rglob("*.py")):
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def _write_manifest(out_dir: Path, dataset: str, tag: str, src: Path, cfg: Config):
    """把本次运行的可追溯信息写入 run_manifest.json。"""
    manifest = {
        "dataset": dataset,
        "tag": tag,
        "input": str(src),
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "code_sha256": _code_sha256(),
        "config": asdict(cfg),
    }
    (out_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def build_config(args) -> Config:
    return Config(
        conf=args.conf, iou=args.iou, tracker=args.tracker, ball_conf=args.ball_conf,
        min_frames_abs=args.min_frames, min_frames_ratio=args.min_frames_ratio,
        scale_box_ratio=args.scale_box_ratio,
        min_box_height_ratio=args.min_box_height_ratio,
        possession_threshold=args.possession_threshold,
        conf_ref_dist=args.conf_ref_dist,
        main_candidates=args.main_candidates,
        ball_ok_min_frames=args.ball_ok_min_frames,
        ball_ok_frame_ratio=args.ball_ok_ratio,
        ball_gap_clear=args.ball_gap_clear,
        motion_min_ball_share=args.motion_min_ball_share,
        motion_tie_delta=args.motion_tie_delta,
        motion_tie_share=args.motion_tie_share,
        amp_guard_share=args.amp_guard_share,
        amp_guard_leader_dist=args.amp_guard_dist,
        amp_guard_rival_amp_ratio=args.amp_guard_rival_ratio,
        amp_guard_rival_dist_min=args.amp_guard_rival_dist_min,
        amp_guard_rival_dist_max=args.amp_guard_rival_dist_max,
        sync_guard_share=args.sync_guard_share,
        sync_ball_span_norm=args.sync_ball_span,
        sync_leader_span_ratio=args.sync_leader_span_ratio,
        sync_rival_span_ratio=args.sync_rival_span_ratio,
        sync_rival_scale_ratio=args.sync_rival_scale_ratio,
        abstain_single=not args.no_abstain,
        abstain_min_vote_ratio=args.abstain_min_vote_ratio,
        abstain_min_dist=args.abstain_min_dist,
        stitch=not args.no_stitch, stitch_gap_sec=args.stitch_gap_sec,
        stitch_dist=args.stitch_dist,
        stitch_size_min=args.stitch_size_min, stitch_size_max=args.stitch_size_max,
        recover=not args.no_recover, recover_ratio=args.recover_ratio,
        recover_radius=args.recover_radius, recover_size=args.recover_size,
        recover_conf=args.recover_conf,
        recover_min_share=args.recover_min_share,
        recover_link_gap=args.recover_link_gap,
        recover_link_dist=args.recover_link_dist,
        quadrant=not args.no_quadrant,
        quadrant_overlap=args.quadrant_overlap,
        quadrant_tile_width=args.quadrant_tile_width,
        write_video=not args.no_video,
    )


def _resolve_model(name: str) -> str:
    """如果默认路径在当前目录找不到，去 models/ 下找。"""
    p = Path(name)
    if p.is_file():
        return str(p)
    alt = MODELS_DIR / p.name
    if alt.is_file():
        return str(alt)
    return name  # 留给 ultralytics 自己处理


def main():
    ap = argparse.ArgumentParser(description="识别足球过人动作的完成者（球权为主判据）")
    ap.add_argument("--input", default=r"D:\clips\多人丸子")
    ap.add_argument("--output", default=None,
                    help="输出目录；不指定时自动生成 runs/<数据集>__<标签>")
    ap.add_argument("--dataset", default=None,
                    help="数据集名（缺省取 --input 所在目录名），用于 run 目录与追溯")
    ap.add_argument("--tag", default=None,
                    help="本次运行标签，用于区分参数实验（缺省用时间戳）")
    ap.add_argument("--pose-model", default=str(MODELS_DIR / "yolo11s-pose.pt"))
    ap.add_argument("--det-model", default=str(MODELS_DIR / "yolo11s.pt"))
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 个视频（0=全部）")
    # 检测/跟踪
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.6)
    ap.add_argument("--tracker", default="bytetrack.yaml")
    ap.add_argument("--ball-conf", type=float, default=0.10)
    # 候选过滤与判定
    ap.add_argument("--min-frames", type=int, default=8)
    ap.add_argument("--min-frames-ratio", type=float, default=0.20)
    ap.add_argument("--scale-box-ratio", type=float, default=SCALE_BOX_RATIO)
    ap.add_argument("--min-box-height-ratio", type=float, default=0.10)
    ap.add_argument("--possession-threshold", type=float, default=0.50)
    ap.add_argument("--conf-ref-dist", type=float, default=1.5,
                    help="人球距离为该值（身位）时置信度为 1.0，越远越低")
    # 候选池与球权判定
    ap.add_argument("--main-candidates", type=int, default=4)
    ap.add_argument("--ball-ok-min-frames", type=int, default=6)
    ap.add_argument("--ball-ok-ratio", type=float, default=0.15)
    ap.add_argument("--ball-gap-clear", type=float, default=0.05)
    ap.add_argument("--motion-min-ball-share", type=float, default=0.10)
    ap.add_argument("--motion-tie-delta", type=float, default=0.10)
    ap.add_argument("--motion-tie-share", type=float, default=0.40)
    # 幅度守卫
    ap.add_argument("--amp-guard-share", type=float, default=0.75)
    ap.add_argument("--amp-guard-dist", type=float, default=0.8)
    ap.add_argument("--amp-guard-rival-ratio", type=float, default=1.2)
    ap.add_argument("--amp-guard-rival-dist-min", type=float, default=0.3)
    ap.add_argument("--amp-guard-rival-dist-max", type=float, default=5.0)
    # 同步性守卫
    ap.add_argument("--sync-guard-share", type=float, default=0.90)
    ap.add_argument("--sync-ball-span", type=float, default=2.0)
    ap.add_argument("--sync-leader-span-ratio", type=float, default=0.40)
    ap.add_argument("--sync-rival-span-ratio", type=float, default=2.0)
    ap.add_argument("--sync-rival-scale-ratio", type=float, default=1.5)
    # 弃权门
    ap.add_argument("--no-abstain", action="store_true",
                    help="关闭唯一候选弃权门")
    ap.add_argument("--abstain-min-vote-ratio", type=float, default=0.50,
                    help="唯一候选得票/球可见帧低于该值视为缺乏球权证据")
    ap.add_argument("--abstain-min-dist", type=float, default=1.5,
                    help="唯一候选离球超过该身位数才考虑弃权")
    # 轨迹拼接
    ap.add_argument("--no-stitch", action="store_true")
    ap.add_argument("--stitch-gap-sec", type=float, default=0.8)
    ap.add_argument("--stitch-dist", type=float, default=1.5)
    ap.add_argument("--stitch-size-min", type=float, default=0.6)
    ap.add_argument("--stitch-size-max", type=float, default=1.6)
    # 球锚点重检
    ap.add_argument("--no-recover", action="store_true")
    ap.add_argument("--recover-ratio", type=float, default=1.0)
    ap.add_argument("--recover-radius", type=int, default=160)
    ap.add_argument("--recover-size", type=int, default=640)
    ap.add_argument("--recover-conf", type=float, default=0.25,
                    help="球锚点局部重检的检测置信度阈值")
    ap.add_argument("--recover-min-share", type=float, default=0.25)
    ap.add_argument("--recover-link-gap", type=int, default=5)
    ap.add_argument("--recover-link-dist", type=float, default=1.2)
    # 远景四象限兜底
    ap.add_argument("--no-quadrant", action="store_true",
                    help="禁用远景四象限放大兜底（仅用全画面检测）")
    ap.add_argument("--quadrant-overlap", type=float, default=0.15)
    ap.add_argument("--quadrant-tile-width", type=int, default=640)
    # 输出
    ap.add_argument("--no-video", action="store_true", help="跳过标注视频与曲线，仅输出指标")
    args = ap.parse_args()
    cfg = build_config(args)

    src = Path(args.input)
    if args.output:
        out_dir = Path(args.output)
    else:
        dataset = args.dataset or (src.parent.name if src.is_file() else src.name)
        tag = args.tag or datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        out_dir = RUNS_DIR / f"{_slug(dataset)}__{_slug(tag)}"
    out_dir.mkdir(parents=True, exist_ok=True)
    videos = list_videos(src)
    if args.limit > 0:
        videos = videos[:args.limit]
    if not videos:
        print(f"[!] {src} 下没有找到视频文件")
        return

    pose_model_path = _resolve_model(args.pose_model)
    det_model_path = _resolve_model(args.det_model)

    dataset = args.dataset or (src.parent.name if src.is_file() else src.name)
    tag = args.tag
    if not tag and "__" in out_dir.name:
        tag = out_dir.name.split("__", 1)[-1]
    _write_manifest(out_dir, dataset, tag, src, cfg)
    print(f"[*] 数据集={dataset} 标签={tag} 输出={out_dir}")
    print("[*] 参数: " + json.dumps(asdict(cfg), ensure_ascii=False))
    model = YOLO(pose_model_path)
    det_model = YOLO(det_model_path)
    print(f"[*] 共 {len(videos)} 个视频，输出目录: {out_dir}")
    rows = []
    for i, v in enumerate(videos, 1):
        print(f"\n[{i}/{len(videos)}] {v.name}")
        try:
            r = process_video(model, det_model, v, out_dir, cfg,
                              dataset=dataset, tag=tag)
        except Exception as e:
            print(f"    [!] 处理失败: {e}")
            rows.append({"video": v.name, "error": str(e)})
            continue
        rows.append(r)
        if r["winner_track_id"] is not None:
            print(f"    过人者: ID {r['winner_track_id']} (score {r['winner_motion_score']}, "
                  f"amp {r['winner_amplitude']:.3f})"
                  + (f"  对比 ID {r['runner_up_track_id']} "
                     f"({r['runner_up_amplitude']:.3f}, 比值 {r.get('amplitude_ratio')}x)"
                     if r.get("runner_up_track_id") is not None else "")
                  + f"  判定依据: {r['decision_basis']}"
                  + (f"  置信度: {r['confidence_level']}({r['confidence']})"
                     if r.get("confidence") is not None else "")
                  + (f"  拼接 {r['stitch_merged']}" if r["stitch_merged"] else "")
                  + (f"  [{r['note']}]" if r["note"] else ""))
        else:
            print(f"    未识别出过人者 {r['note']}")

    # 汇总 CSV
    csv_path = out_dir / "summary.csv"
    fields = ["video", "n_frames", "winner_track_id", "winner_motion_score",
              "winner_amplitude", "winner_ball_share", "winner_ball_dist_med",
              "confidence", "confidence_level", "decision_basis",
              "amplitude_winner_track_id", "runner_up_track_id", "runner_up_amplitude",
              "amplitude_ratio", "tracks_after_stitch", "stitch_merged",
              "ball_visible_frames", "ball_anchor_recovered", "note"]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    (out_dir / "summary.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n[+] 汇总结果: {csv_path}")


if __name__ == "__main__":
    main()
