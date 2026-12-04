"""
Pipeline Tổng Thể:
  Camera -> [0] Pool ROI -> [1] RF-DETR Large (+Tiling + Top-Down Pose) -> [2] BoT-SORT + ReID
         -> [3+4] Two-Stream (PoseC3D + Gated RGB + Quỹ đạo) Late Fusion
         -> HOẶC [5] Safety Net (chống ID-Switch) -> [6] Cảnh báo đa cấp.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time
import cv2
import numpy as np

from src.roi.pool_roi import PoolROIManager
from src.detector.person_detector import PoolPersonDetector
from src.tracker.pool_tracker import PoolBoTSORTTracker
from src.behavior.two_stream import TwoStreamBehaviorAnalyzer
from src.safety_net.safety_rules import PoolSafetyNet


class DrowningMonitorPipeline:
    def __init__(
        self,
        roi_json: str | Path | None = None,
        detector_backend: str = "auto",
        enable_tiling: bool = False,
    ):
        project_root = Path(__file__).resolve().parents[1]
        default_roi = project_root / "weights" / "pool_roi.json"
        roi_path = Path(roi_json) if roi_json else default_roi

        self.roi = PoolROIManager.from_json(roi_path)
        self.detector = PoolPersonDetector(backend=detector_backend, enable_tiling=enable_tiling)
        self.tracker = PoolBoTSORTTracker()
        self.behavior = TwoStreamBehaviorAnalyzer()
        self.safety_net = PoolSafetyNet()

    def reset_state(self):
        """Làm mới bộ theo dõi ID và Lưới an toàn khi đổi sang video mới hoặc ảnh tĩnh lẻ."""
        self.tracker = PoolBoTSORTTracker()
        self.safety_net = PoolSafetyNet()

    def process_frame(self, frame_bgr: np.ndarray, timestamp: float, single_image_mode: bool = False) -> dict:
        """Xử lý 1 khung hình tại thời điểm `timestamp` (giây)."""
        if single_image_mode:
            self.reset_state()

        # [0] Cập nhật mặt nạ phân vùng hồ bơi (Lòng hồ | Mép hồ | Bờ khô)
        self.roi.update_frame(frame_bgr)

        # [1] Phát hiện toàn bộ người bằng RF-DETR Large & tách Bờ khô (DECK) khỏi Vùng nước
        all_dets = self.detector.detect(frame_bgr)
        water_dets, deck_dets = self.roi.filter_water_detections(all_dets)

        # [1b] Top-Down Pose chỉ cho người đang ở trong vùng nước
        self.detector.enrich_pose_for_water_dets(frame_bgr, water_dets)

        # [2] Theo dõi ID (BoT-SORT + ReID) cho người trong vùng nước
        active_tracks, lost_tracks = self.tracker.update(frame_bgr, water_dets, timestamp)

        # [5] Đánh giá Lưới an toàn (chỉ kích hoạt trên luồng video/camera nhiều frame)
        if single_image_mode:
            active_safety_alerts, lost_safety_alerts = {}, []
        else:
            active_safety_alerts, lost_safety_alerts = self.safety_net.evaluate(
                active_tracks, lost_tracks, timestamp
            )

        # [3 + 4] Phân loại hành vi 2 luồng + Kết hợp kiểu HOẶC với Lưới an toàn
        swimmer_results = []
        for trk in active_tracks:
            beh = self.behavior.analyze_track(trk)
            risk_score = beh["risk_score"]
            reasons = list(beh["reasons"])

            if trk.track_id in active_safety_alerts:
                s_alert = active_safety_alerts[trk.track_id]
                risk_score = max(risk_score, s_alert.risk_score)
                reasons.insert(0, s_alert.reason)

            if risk_score >= 0.55:
                status = "NGUY HIỂM"
            elif risk_score >= 0.35:
                status = "CẢNH BÁO"
            else:
                status = "AN TOÀN"

            latest_kp = trk.pose_buffer[-1] if len(trk.pose_buffer) > 0 else np.zeros((17, 3), dtype=np.float32)

            swimmer_results.append({
                "id": trk.track_id,
                "bbox": trk.bbox.tolist(),
                "conf": 0.90,
                "zone": trk.zone,
                "risk_score": risk_score,
                "status": status,
                "action_label": beh.get("action_label", status),
                "rgb_gated_on": beh["rgb_gated_on"],
                "ml_active": bool(beh.get("ml_active", False)),
                "p_rgb": beh.get("p_rgb"),
                "p_pose": beh.get("p_pose"),
                "p_ml": beh.get("p_ml"),
                "trajectory": beh["trajectory"],
                "reasons": reasons,
                "keypoints": latest_kp[:, :2].tolist(),
                "kp_conf": latest_kp[:, 2].tolist(),
                "history_pts": [(int(h[1]), int(h[2])) for h in list(trk.history)[-25:]],
            })

        return {
            "timestamp": timestamp,
            "swimmers": swimmer_results,
            "deck_persons": deck_dets,
            "lost_alerts": lost_safety_alerts,
        }

    def render(self, frame_bgr: np.ndarray, output: dict, draw_roi: bool = True) -> np.ndarray:
        vis = self.roi.draw_overlay(frame_bgr) if draw_roi else frame_bgr.copy()

        for d in output["deck_persons"]:
            x1, y1, x2, y2 = map(int, d["bbox"])
            cv2.rectangle(vis, (x1, y1), (x2, y2), (120, 200, 120), 2)
            cv2.putText(vis, "TREN BO (AN TOAN)", (x1, max(18, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 200, 120), 2)

        for s in output["swimmers"]:
            x1, y1, x2, y2 = map(int, s["bbox"])
            risk = s["risk_score"]
            if s["status"] == "NGUY HIỂM":
                color = (0, 0, 255)
            elif s["status"] == "CẢNH BÁO":
                color = (0, 165, 255)
            else:
                color = (0, 210, 60)

            pts = s["history_pts"]
            if len(pts) >= 2:
                cv2.polylines(vis, [np.array(pts, dtype=np.int32)], False, color, 2)

            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            tag = f"ID#{s['id']} {s['status']} {risk * 100:.0f}%"
            if s["rgb_gated_on"]:
                tag += " +RGB"
            cv2.putText(vis, tag, (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        for la in output["lost_alerts"]:
            x1, y1, x2, y2 = map(int, la.bbox)
            color = (0, 0, 255) if la.level == "CRITICAL" else (0, 140, 255)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 3)
            cv2.putText(vis, f"MAT DAU ID#{la.track_id} ({la.level})", (x1, max(22, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        return vis


def run_cli():
    parser = argparse.ArgumentParser(description="Chạy Pipeline phát hiện đuối nước RF-DETR + BoT-SORT + Safety Net")
    parser.add_argument("--source", type=str, required=True, help="Đường dẫn ảnh hoặc video đầu vào")
    parser.add_argument("--output", type=str, default="output_monitor.mp4", help="Đường dẫn lưu kết quả")
    parser.add_argument("--roi", type=str, default=None, help="File JSON đa giác mặt nước")
    parser.add_argument("--tiling", action="store_true", help="Bật cắt ô Tiling cho người ở xa")
    args = parser.parse_args()

    pipeline = DrowningMonitorPipeline(roi_json=args.roi, enable_tiling=args.tiling)
    src = Path(args.source)

    if src.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        img = cv2.imread(str(src))
        res = pipeline.process_frame(img, timestamp=0.0, single_image_mode=True)
        vis = pipeline.render(img, res)
        cv2.imwrite(args.output, vis)
        print(f"[OK] Đã lưu ảnh kết quả tại: {args.output} | Người dưới nước: {len(res['swimmers'])} | Trên bờ: {len(res['deck_persons'])}")
        return

    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    idx = 0
    t0 = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        ts = idx / fps
        res = pipeline.process_frame(frame, timestamp=ts)
        vis = pipeline.render(frame, res)
        writer.write(vis)
        idx += 1
        if idx % 50 == 0:
            print(f"  Đã xử lý {idx} frames ({idx / max(time.time() - t0, 1e-4):.1f} FPS)")

    cap.release()
    writer.release()
    print(f"[OK] Hoàn tất xuất video: {args.output}")


if __name__ == "__main__":
    run_cli()
