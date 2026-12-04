"""
Kiểm chứng định lượng End-to-End trên video thực tế hoàn toàn chưa từng thấy (Out-of-Domain):
  - Positive test: `Drowning PSA.mp4` (1.0 FPS, toàn bộ video).
  - Negative holdout (FAR/giờ): 4 video bơi bình thường KHÔNG nằm trong tập Hard-Negative:
      1. Bác Sĩ U70 Bơi 2000m...
      2. Bơi Chó Phần 2
      3. HƯỚNG DẪN BƠI TOTAL IMMERION
      4. Swim Like A Fish - Addie & Evan
  - Lưu báo cáo tại `results/video_far_eval.json`.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
import unicodedata

import cv2
from scipy.stats import chi2

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import DrowningMonitorPipeline
from src.roi.pool_roi import PoolROIManager

VIDEO_DIR = PROJECT_ROOT / "datasets" / "new_dataset" / "video"
OUT_JSON = PROJECT_ROOT / "results" / "video_far_eval.json"


def norm_ascii(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower()


def find_eval_videos(video_dir: Path) -> tuple[Path | None, list[Path]]:
    mp4s = sorted(
        [Path(e.path) for e in os.scandir(video_dir) if e.is_file() and e.name.lower().endswith(".mp4")],
        key=lambda p: p.name,
    )
    psa = None
    for p in mp4s:
        if "drowning psa" in norm_ascii(p.name):
            psa = p
            break

    holdout_matchers = [
        lambda n: "bac si u70" in n,
        lambda n: "boi cho" in n and "phan 2" in n,
        lambda n: "total immer" in n,
        lambda n: "swim like a fish" in n,
    ]
    holdouts: list[Path] = []
    for fn in holdout_matchers:
        for p in mp4s:
            if p not in holdouts and fn(norm_ascii(p.name)):
                holdouts.append(p)
                break
    return psa, holdouts


def poisson_ci(k: int, hours: float) -> list[float]:
    if hours <= 0:
        return [0.0, 0.0]
    lo = float(chi2.ppf(0.025, 2 * k) / 2.0) if k > 0 else 0.0
    hi = float(chi2.ppf(0.975, 2 * (k + 1)) / 2.0)
    return [round(lo / hours, 2), round(hi / hours, 2)]


def eval_single_video(
    pipeline: DrowningMonitorPipeline,
    video_path: Path,
    proc_fps: float,
    max_sec: float | None,
    rearm_sec: float = 10.0,
) -> dict:
    pipeline.reset_state()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được video: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    step = max(1, int(round(src_fps / proc_fps)))

    max_frame = total_frames
    if max_sec is not None:
        max_frame = min(total_frames, int(round(max_sec * src_fps)))

    last_alarm_ts: dict[str, float] = {}
    alarms: list[dict] = []
    swimmer_evals = 0
    rgb_gated_on = 0
    frames_processed = 0
    proc_times_ms: list[float] = []
    last_ts = 0.0

    idx = 0
    while idx < max_frame:
        ok = cap.grab()
        if not ok:
            break
        if idx % step != 0:
            idx += 1
            continue
        ok, frame = cap.retrieve()
        if not ok or frame is None:
            break

        fh, fw = frame.shape[:2]
        if max(fh, fw) > 960:
            scale = 960.0 / float(max(fh, fw))
            frame = cv2.resize(frame, (int(round(fw * scale)), int(round(fh * scale))), interpolation=cv2.INTER_AREA)

        ts = idx / src_fps
        last_ts = ts
        t0 = time.perf_counter()
        res = pipeline.process_frame(frame, timestamp=ts, single_image_mode=False)
        proc_times_ms.append((time.perf_counter() - t0) * 1000.0)
        frames_processed += 1

        for s in res["swimmers"]:
            swimmer_evals += 1
            if s.get("rgb_gated_on"):
                rgb_gated_on += 1
            if s["risk_score"] >= 0.55:
                key = f"beh_{s['id']}"
                if ts - last_alarm_ts.get(key, -1e9) >= rearm_sec:
                    last_alarm_ts[key] = ts
                    alarms.append({
                        "t": round(ts, 1),
                        "id": int(s["id"]),
                        "type": "behavior",
                        "risk": round(float(s["risk_score"]), 3),
                    })

        for la in res["lost_alerts"]:
            if la.level == "CRITICAL":
                key = f"lost_{la.track_id}"
                if ts - last_alarm_ts.get(key, -1e9) >= rearm_sec:
                    last_alarm_ts[key] = ts
                    alarms.append({
                        "t": round(ts, 1),
                        "id": int(la.track_id),
                        "type": "lost_critical",
                        "risk": round(float(la.risk_score), 3),
                    })

        idx += 1

    cap.release()
    eval_dur = last_ts + (1.0 / proc_fps) if frames_processed > 0 else 0.0
    n_beh = sum(1 for a in alarms if a["type"] == "behavior")
    n_lost = sum(1 for a in alarms if a["type"] == "lost_critical")

    return {
        "video": video_path.name,
        "frames_processed": frames_processed,
        "eval_sec": round(eval_dur, 1),
        "swimmer_evals": swimmer_evals,
        "rgb_gated_rate": round(rgb_gated_on / max(swimmer_evals, 1), 4),
        "avg_ms_per_frame": round(sum(proc_times_ms) / max(len(proc_times_ms), 1), 1),
        "alarms_total": len(alarms),
        "alarms_behavior": n_beh,
        "alarms_lost_critical": n_lost,
        "alarms": alarms,
    }


def main():
    parser = argparse.ArgumentParser(description="Đánh giá FAR/giờ và Drowning PSA trên video chưa từng thấy")
    parser.add_argument("--fps", type=float, default=0.5, help="Tần số quét cho 4 video holdout (mặc định 0.5 FPS)")
    parser.add_argument("--max-sec", type=float, default=180.0, help="Giới hạn số giây đầu mỗi video holdout")
    parser.add_argument("--full", action="store_true", help="Quét toàn bộ thời lượng 4 video holdout")
    args = parser.parse_args()

    max_sec = None if args.full else args.max_sec
    psa_path, holdout_paths = find_eval_videos(VIDEO_DIR)

    pipeline = DrowningMonitorPipeline(roi_json=None, detector_backend="rfdetr", enable_tiling=False)
    # Sử dụng Auto Water Segmentation vì mỗi video YouTube có góc máy khác nhau
    pipeline.roi = PoolROIManager(polygon=None, auto_water_fallback=True)

    psa_res = None
    if psa_path is not None:
        print(f"[PSA] Đang kiểm tra video đuối nước thật: {psa_path.name} (1.0 FPS)...")
        psa_res = eval_single_video(pipeline, psa_path, proc_fps=1.0, max_sec=None)
        print(f"      -> Báo động trên Drowning PSA: {psa_res['alarms_total']} ({psa_res['alarms']})")

    holdout_results: list[dict] = []
    total_sec = 0.0
    total_alarms = 0
    total_beh = 0
    total_lost = 0
    all_ms: list[float] = []
    all_sw = 0
    all_gated = 0

    for vp in holdout_paths:
        print(f"[Holdout] Đang đánh giá: {vp.name} (fps={args.fps}, max_sec={max_sec})...")
        r = eval_single_video(pipeline, vp, proc_fps=args.fps, max_sec=max_sec)
        holdout_results.append(r)
        total_sec += r["eval_sec"]
        total_alarms += r["alarms_total"]
        total_beh += r["alarms_behavior"]
        total_lost += r["alarms_lost_critical"]
        all_ms.append(r["avg_ms_per_frame"])
        all_sw += r["swimmer_evals"]
        all_gated += int(round(r["rgb_gated_rate"] * r["swimmer_evals"]))
        print(
            f"      -> {r['eval_sec']}s | {r['alarms_total']} báo động "
            f"(beh={r['alarms_behavior']}, lost={r['alarms_lost_critical']}) | {r['avg_ms_per_frame']} ms/frame"
        )

    total_hours = total_sec / 3600.0
    far = round(total_alarms / total_hours, 2) if total_hours > 0 else 0.0
    summary = {
        "ml_enabled": bool(pipeline.behavior.ml_enabled),
        "proc_fps_holdout": args.fps,
        "max_sec_holdout": max_sec,
        "holdout_hours": round(total_hours, 4),
        "holdout_alarms_total": total_alarms,
        "holdout_alarms_behavior": total_beh,
        "holdout_alarms_lost": total_lost,
        "FAR_per_hour": far,
        "FAR_CI95": poisson_ci(total_alarms, total_hours),
        "overall_rgb_gated_rate": round(all_gated / max(all_sw, 1), 4),
        "mean_ms_per_frame": round(sum(all_ms) / max(len(all_ms), 1), 1),
    }

    report = {
        "summary": summary,
        "psa_result": psa_res,
        "holdout_videos": holdout_results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] Đã lưu kết quả đánh giá video tại: {OUT_JSON}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
