"""
Backend Giám Sát An Toàn Hồ Bơi (Kiến trúc Thế hệ Mới)
  [0] Pool ROI Masking (Lòng hồ | Mép hồ | Bờ khô)
  [1] RF-DETR Large (+ Tiling cho vùng xa)
  [2] BoT-SORT + ReID & Phân tích Quỹ đạo
  [3+4] Two-Stream Behavior (PoseC3D + Gated RGB Late Fusion)
  [5] Lưới an toàn chống ID-Switch (Mất dấu giữa hồ / Chìm đầu kéo dài)
"""
from __future__ import annotations

import base64
from datetime import datetime
import json
import os
import re
import sys
import time
from typing import Dict, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.pipeline import DrowningMonitorPipeline

WEIGHTS_DIR = os.path.join(PROJECT_ROOT, "weights")
ROI_JSON_PATH = os.path.join(WEIGHTS_DIR, "pool_roi.json")
FRONTEND_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "frontend"))

SKELETON_PAIRS = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (11, 12), (5, 11), (6, 12), (11, 13), (13, 15), (12, 14), (14, 16)
]

ZONE_LABELS_VI = {
    "INNER_WATER": "Lòng hồ",
    "EDGE": "Mép hồ",
    "DECK": "Trên bờ",
}

ZONE_ASCII = {
    "INNER_WATER": "Long ho",
    "EDGE": "Mep ho",
    "DECK": "Tren bo",
}

app = FastAPI(
    title="Pool Safety Surveillance API",
    description="RF-DETR Large + Pool ROI + BoT-SORT + Two-Stream + Safety Net",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if os.path.exists(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIR), name="assets")

# ─── Khởi tạo Pipeline Thế Hệ Mới ────────────────────────────────────────────
monitor_pipeline = DrowningMonitorPipeline(roi_json=ROI_JSON_PATH)
DETECTOR_NAME = "RF-DETR Large" if monitor_pipeline.detector.backend == "rfdetr" else "YOLO Fallback"
if monitor_pipeline.behavior.ml_enabled:
    ACTIVE_MODE_LABEL = f"{DETECTOR_NAME} + BoT-SORT + Two-Stream ML (DINOv2+Pose) + Safety Net"
else:
    ACTIVE_MODE_LABEL = f"{DETECTOR_NAME} + BoT-SORT + Heuristic + Safety Net"


class RuntimeSettings:
    def __init__(self):
        self.show_roi: bool = True
        self.show_pose: bool = False  # Tắt mặc định để hiển thị khung RF-DETR + Quỹ đạo BoT-SORT sạch sẽ
        self.start_time: float = time.time()
        self.frame_count: int = 0
        self.total_detections: int = 0
        self.total_alerts: int = 0
        self.alert_history: List[Dict] = []
        self.last_alert_time: Dict[str, float] = {}
        self.alert_cooldown: float = 8.0
        self.last_uploaded_frame: Optional[np.ndarray] = None

    def trigger_alert(self, key: str, zone_vi: str, track_id: int, risk_score: float, reason: str) -> Optional[Dict]:
        now = time.time()
        if key in self.last_alert_time and (now - self.last_alert_time[key]) < self.alert_cooldown:
            return None
        self.last_alert_time[key] = now
        self.total_alerts += 1
        alert = {
            "id": self.total_alerts,
            "time": datetime.now().strftime("%H:%M:%S"),
            "zone": zone_vi,
            "person_id": track_id,
            "confidence": round(risk_score * 100, 1),
            "reason": reason,
            "status": "NGUY HIỂM",
        }
        self.alert_history.insert(0, alert)
        if len(self.alert_history) > 50:
            self.alert_history.pop()
        return alert


runtime = RuntimeSettings()


class ConfigUpdatePayload(BaseModel):
    enable_tiling: Optional[bool] = None
    show_roi: Optional[bool] = None
    show_pose: Optional[bool] = None
    disappear_crit_sec: Optional[float] = None
    submerge_crit_sec: Optional[float] = None


class ROIPolygonPayload(BaseModel):
    points: List[List[float]]  # [[nx, ny], ...] chuẩn hóa trong khoảng [0, 1]


def frame_to_base64(frame: np.ndarray) -> str:
    _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return base64.b64encode(buffer).decode("utf-8")


def render_surveillance_frame(frame_bgr: np.ndarray, detections: List[Dict]) -> np.ndarray:
    """Vẽ trực quan hóa chuẩn Trạm giám sát: Biên vùng nước ROI + Khung RF-DETR + Quỹ đạo BoT-SORT."""
    vis = monitor_pipeline.roi.draw_overlay(frame_bgr) if runtime.show_roi else frame_bgr.copy()
    h, w = vis.shape[:2]

    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        risk = det["risk_score"]
        zone = det.get("zone", "INNER_WATER")
        is_vanished = det.get("is_vanished", False)

        if zone == "DECK":
            stroke = (145, 140, 132)
            tag_bg = (30, 28, 25)
            tag_fg = (195, 200, 204)
        elif risk >= 0.55 or is_vanished:
            stroke = (41, 56, 217)     # Đỏ cứu hộ #D93829
            tag_bg = (41, 56, 217)
            tag_fg = (255, 255, 255)
        elif risk >= 0.35:
            stroke = (43, 138, 200)    # Hổ phách #C88A2B
            tag_bg = (43, 138, 200)
            tag_fg = (255, 255, 255)
        else:
            stroke = (239, 236, 230)   # Trắng bạc đơn sắc #E6ECEF
            tag_bg = (34, 30, 25)
            tag_fg = (239, 236, 230)

        thickness = 3 if (risk >= 0.55 or is_vanished) else 2
        cv2.rectangle(vis, (x1, y1), (x2, y2), stroke, thickness)

        # Vẽ quỹ đạo di chuyển BoT-SORT & điểm tâm đối tượng
        hist_pts = det.get("history_pts") or []
        if len(hist_pts) >= 2:
            cv2.polylines(vis, [np.array(hist_pts, dtype=np.int32)], False, stroke, 2, cv2.LINE_AA)
        if zone != "DECK":
            cx, cy = int(0.5 * (x1 + x2)), int(0.5 * (y1 + y2))
            cv2.circle(vis, (cx, cy), 3, stroke, -1, cv2.LINE_AA)

        # Chỉ vẽ khớp xương nếu người dùng chủ động bật tùy chọn kiểm tra Pose
        if runtime.show_pose and zone != "DECK":
            kpts = det.get("keypoints") or []
            kp_conf = det.get("kp_conf") or []
            for (a, b) in SKELETON_PAIRS:
                if a < len(kpts) and b < len(kpts) and kp_conf[a] > 0.15 and kp_conf[b] > 0.15:
                    pa = (int(kpts[a][0]), int(kpts[a][1]))
                    pb = (int(kpts[b][0]), int(kpts[b][1]))
                    cv2.line(vis, pa, pb, stroke, 1, cv2.LINE_AA)

        z_txt = ZONE_ASCII.get(zone, "Vung nuoc")
        if is_vanished:
            label = f"MAT DAU ID#{det['id']} | NGUY HIEM ({risk*100:.0f}%)"
        elif zone == "DECK":
            label = "Tren bo | AN TOAN (da loc)"
        elif risk >= 0.55:
            label = f"ID#{det['id']} {z_txt} | DUOI NUOC ({risk*100:.0f}%)"
        elif risk >= 0.35:
            label = f"ID#{det['id']} {z_txt} | THEO DOI ({risk*100:.0f}%)"
        else:
            label = f"ID#{det['id']} {z_txt} | AN TOAN ({risk*100:.0f}%)"

        if det.get("rgb_gated_on"):
            label += " [RGB]"

        label_y = max(y1 - 6, 20)
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        cv2.rectangle(vis, (x1, label_y - lh - 6), (x1 + lw + 10, label_y + 3), tag_bg, -1)
        cv2.rectangle(vis, (x1, label_y - lh - 6), (x1 + lw + 10, label_y + 3), stroke, 1)
        cv2.putText(vis, label, (x1 + 5, label_y - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, tag_fg, 1, cv2.LINE_AA)

    ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(vis, ts_str, (12, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (190, 198, 204), 1, cv2.LINE_AA)
    return vis


def execute_pipeline(frame: np.ndarray, timestamp: float, single_image_mode: bool = False) -> tuple[List[Dict], Dict, List[Dict]]:
    out = monitor_pipeline.process_frame(frame, timestamp=timestamp, single_image_mode=single_image_mode)
    dets: List[Dict] = []
    alerts_triggered: List[Dict] = []

    counts = {
        "inner_water": 0,
        "edge": 0,
        "deck": len(out["deck_persons"]),
        "vanished": len(out["lost_alerts"]),
    }

    for s in out["swimmers"]:
        zone = s["zone"]
        if zone == "INNER_WATER":
            counts["inner_water"] += 1
        else:
            counts["edge"] += 1

        zone_vi = ZONE_LABELS_VI.get(zone, "Lòng hồ")
        det_item = {
            "id": s["id"],
            "bbox": s["bbox"],
            "zone": zone,
            "zone_vi": zone_vi,
            "risk_score": float(s["risk_score"]),
            "status": s["status"],
            "action_label": s.get("action_label", s["status"]),
            "rgb_gated_on": bool(s["rgb_gated_on"]),
            "ml_active": bool(s.get("ml_active", False)),
            "p_rgb": s.get("p_rgb"),
            "p_pose": s.get("p_pose"),
            "trajectory": s["trajectory"],
            "risk_factors": s["reasons"],
            "keypoints": s["keypoints"],
            "kp_conf": s["kp_conf"],
            "history_pts": s.get("history_pts", []),
            "is_vanished": False,
        }
        dets.append(det_item)

        if s["risk_score"] >= 0.55:
            reason_str = s["reasons"][0] if s["reasons"] else "Phát hiện hành vi nguy hiểm dưới nước"
            al = runtime.trigger_alert(f"trk_{s['id']}", zone_vi, s["id"], s["risk_score"], reason_str)
            if al:
                alerts_triggered.append(al)

    for la in out["lost_alerts"]:
        det_item = {
            "id": la.track_id,
            "bbox": la.bbox,
            "zone": "INNER_WATER",
            "zone_vi": "Lòng hồ (Mất dấu)",
            "risk_score": float(la.risk_score),
            "status": "NGUY HIỂM" if la.level == "CRITICAL" else "CẢNH BÁO",
            "rgb_gated_on": False,
            "trajectory": {"speed_px_s": 0.0, "net_displacement_ratio": 0.0, "head_submerged_sec": 0.0},
            "risk_factors": [la.reason],
            "keypoints": [],
            "kp_conf": [],
            "history_pts": [],
            "is_vanished": True,
        }
        dets.append(det_item)
        if la.level == "CRITICAL":
            al = runtime.trigger_alert(f"lost_{la.track_id}", "Lòng hồ (Mất dấu)", la.track_id, la.risk_score, la.reason)
            if al:
                alerts_triggered.append(al)

    for idx_d, d in enumerate(out["deck_persons"], start=1):
        dets.append({
            "id": f"B{idx_d}",
            "bbox": d["bbox"],
            "zone": "DECK",
            "zone_vi": "Trên bờ",
            "risk_score": 0.0,
            "status": "TRÊN BỜ",
            "rgb_gated_on": False,
            "trajectory": None,
            "risk_factors": ["Đã loại trừ khỏi luồng cảnh báo bởi Pool ROI"],
            "keypoints": [],
            "kp_conf": [],
            "history_pts": [],
            "is_vanished": False,
        })

    return dets, counts, alerts_triggered


# ─── API Endpoints ────────────────────────────────────────────────────────────
@app.get("/")
async def root():
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return JSONResponse({"status": "ok", "mode": ACTIVE_MODE_LABEL})


@app.get("/api/status")
async def get_status():
    return {
        "status": "online",
        "mode": ACTIVE_MODE_LABEL,
        "detector": DETECTOR_NAME,
        "behavior_ml_enabled": bool(monitor_pipeline.behavior.ml_enabled),
        "roi_mode": "Đa giác cố định" if monitor_pipeline.roi.polygon else "Tự động tách mặt nước",
        "tiling_enabled": monitor_pipeline.detector.enable_tiling,
        "frame_count": runtime.frame_count,
        "total_alerts": runtime.total_alerts,
    }


@app.get("/api/config")
async def get_config():
    return {
        "enable_tiling": monitor_pipeline.detector.enable_tiling,
        "show_roi": runtime.show_roi,
        "show_pose": runtime.show_pose,
        "roi_has_polygon": bool(monitor_pipeline.roi.polygon),
        "roi_points": monitor_pipeline.roi.polygon,
        "disappear_crit_sec": monitor_pipeline.safety_net.disappear_crit_sec,
        "submerge_crit_sec": monitor_pipeline.safety_net.submerge_crit_sec,
    }


@app.post("/api/config")
async def update_config(payload: ConfigUpdatePayload):
    if payload.enable_tiling is not None:
        monitor_pipeline.detector.enable_tiling = payload.enable_tiling
    if payload.show_roi is not None:
        runtime.show_roi = payload.show_roi
    if payload.show_pose is not None:
        runtime.show_pose = payload.show_pose
    if payload.disappear_crit_sec is not None:
        val = max(2.0, float(payload.disappear_crit_sec))
        monitor_pipeline.safety_net.disappear_crit_sec = val
        monitor_pipeline.safety_net.disappear_warn_sec = max(1.5, val * 0.55)
    if payload.submerge_crit_sec is not None:
        val = max(3.0, float(payload.submerge_crit_sec))
        monitor_pipeline.safety_net.submerge_crit_sec = val
        monitor_pipeline.safety_net.submerge_warn_sec = max(2.0, val * 0.6)

    # Nếu đang có ảnh tĩnh trên màn hình, render lại ngay theo cấu hình mới
    refreshed = None
    if runtime.last_uploaded_frame is not None:
        dets, counts, _ = execute_pipeline(runtime.last_uploaded_frame, timestamp=0.0, single_image_mode=True)
        vis = render_surveillance_frame(runtime.last_uploaded_frame, dets)
        refreshed = {
            "processed_image": frame_to_base64(vis),
            "detections": dets,
            "zone_counts": counts,
        }

    return {"status": "updated", "config": await get_config(), "refreshed": refreshed}


@app.post("/api/roi")
async def save_roi_polygon(payload: ROIPolygonPayload):
    if len(payload.points) < 3:
        return JSONResponse({"error": "Đa giác vùng hồ cần tối thiểu 3 đỉnh"}, status_code=400)
    pts = [(float(p[0]), float(p[1])) for p in payload.points]
    monitor_pipeline.roi.set_polygon(pts, normalized=True)
    monitor_pipeline.roi.save_json(ROI_JSON_PATH)

    refreshed = None
    if runtime.last_uploaded_frame is not None:
        dets, counts, _ = execute_pipeline(runtime.last_uploaded_frame, timestamp=0.0, single_image_mode=True)
        vis = render_surveillance_frame(runtime.last_uploaded_frame, dets)
        refreshed = {
            "processed_image": frame_to_base64(vis),
            "detections": dets,
            "zone_counts": counts,
        }

    return {"status": "saved", "roi_mode": "Đa giác cố định", "refreshed": refreshed}


@app.delete("/api/roi")
async def reset_roi_to_auto():
    monitor_pipeline.roi.set_polygon(None)
    if os.path.exists(ROI_JSON_PATH):
        os.remove(ROI_JSON_PATH)

    refreshed = None
    if runtime.last_uploaded_frame is not None:
        dets, counts, _ = execute_pipeline(runtime.last_uploaded_frame, timestamp=0.0, single_image_mode=True)
        vis = render_surveillance_frame(runtime.last_uploaded_frame, dets)
        refreshed = {
            "processed_image": frame_to_base64(vis),
            "detections": dets,
            "zone_counts": counts,
        }

    return {"status": "reset", "roi_mode": "Tự động tách mặt nước", "refreshed": refreshed}


@app.get("/api/alerts")
async def get_alerts():
    return {"alerts": runtime.alert_history[:25]}


@app.post("/api/detect/image")
async def detect_image(
    file: UploadFile = File(...),
    timestamp: Optional[float] = Form(None),
):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None:
        return JSONResponse({"error": "Không đọc được dữ liệu hình ảnh"}, status_code=400)

    fname = file.filename or ""
    m_seq = re.match(r"^frame_(\d+)\.jpg$", fname)

    if m_seq:
        seq_idx = int(m_seq.group(1))
        if seq_idx == 0:
            monitor_pipeline.reset_state()
        ts = float(timestamp) if timestamp is not None else (seq_idx * 0.4)
        detections, zone_counts, alerts_triggered = execute_pipeline(frame, timestamp=ts, single_image_mode=False)
    else:
        runtime.last_uploaded_frame = frame.copy()
        detections, zone_counts, alerts_triggered = execute_pipeline(frame, timestamp=0.0, single_image_mode=True)

    runtime.frame_count += 1
    runtime.total_detections += len(detections)
    result_frame = render_surveillance_frame(frame, detections)

    return {
        "detections": detections,
        "zone_counts": zone_counts,
        "alerts": alerts_triggered,
        "processed_image": frame_to_base64(result_frame),
        "mode": ACTIVE_MODE_LABEL,
    }


def extract_normalized_roi_contours(h: int, w: int) -> List[List[List[float]]]:
    """Trích xuất đường biên mặt nước chuẩn hóa [0..1] để Frontend vẽ trực tiếp lên luồng Video 60 FPS."""
    mask = monitor_pipeline.roi._water_mask
    if mask is None or h <= 0 or w <= 0:
        return []
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys: List[List[List[float]]] = []
    for cnt in contours:
        if cv2.contourArea(cnt) < 0.02 * h * w:
            continue
        approx = cv2.approxPolyDP(cnt, epsilon=2.5, closed=True)
        pts = [[round(float(p[0][0]) / w, 4), round(float(p[0][1]) / h, 4)] for p in approx]
        if len(pts) >= 3:
            polys.append(pts)
    return polys


@app.websocket("/ws/video")
async def websocket_video(websocket: WebSocket):
    await websocket.accept()
    monitor_pipeline.reset_state()
    ws_start = time.time()
    try:
        while True:
            raw_msg = await websocket.receive_text()
            msg = json.loads(raw_msg)
            msg_type = msg.get("type")

            if msg_type == "reset":
                monitor_pipeline.reset_state()
                ws_start = time.time()
                continue

            if msg_type == "frame":
                if msg.get("reset"):
                    monitor_pipeline.reset_state()

                img_data = base64.b64decode(msg["data"])
                frame = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    continue

                fh, fw = frame.shape[:2]
                runtime.frame_count += 1
                ts = float(msg["timestamp"]) if msg.get("timestamp") is not None else (time.time() - ws_start)

                detections, zone_counts, new_alerts = execute_pipeline(frame, timestamp=ts, single_image_mode=False)
                runtime.total_detections += len(detections)

                # Chuẩn hóa tọa độ [0..1] để tham chiếu khớp 100% lên khung hình Video gốc đang chạy thời gian thực
                for d in detections:
                    bx1, by1, bx2, by2 = d["bbox"]
                    d["norm_bbox"] = [
                        round(bx1 / fw, 4),
                        round(by1 / fh, 4),
                        round(bx2 / fw, 4),
                        round(by2 / fh, 4),
                    ]
                    d["norm_history"] = [
                        [round(px / fw, 4), round(py / fh, 4)] for (px, py) in (d.get("history_pts") or [])
                    ]
                    kps = d.get("keypoints") or []
                    d["norm_keypoints"] = [
                        [round(float(kp[0]) / fw, 4), round(float(kp[1]) / fh, 4)] for kp in kps
                    ]

                payload_out = {
                    "type": "result",
                    "timestamp": ts,
                    "detections": detections,
                    "zone_counts": zone_counts,
                    "roi_contours": extract_normalized_roi_contours(fh, fw) if runtime.show_roi else [],
                    "show_pose": runtime.show_pose,
                    "new_alerts": new_alerts,
                    "frame_count": runtime.frame_count,
                    "stats": {
                        "total_detections": runtime.total_detections,
                        "total_alerts": runtime.total_alerts,
                        "mode": ACTIVE_MODE_LABEL,
                    },
                }

                if not msg.get("overlay_only", True):
                    vis = render_surveillance_frame(frame, detections)
                    payload_out["frame"] = frame_to_base64(vis)

                await websocket.send_json(payload_out)
            elif msg_type == "ping":
                await websocket.send_json({"type": "pong", "time": time.time()})
    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"[WS Error] {e}")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
