"""
Module [1] Person Detector (RF-DETR Large + Tiling + Top-Down Pose Crop).
  - Ưu tiên nạp trọng số `weights/rfdetr_pool_best.pth` (RF-DETR Large đã fine-tune trên bể bơi).
  - Tích hợp Tiling (cắt ô chồng lấp + gộp NMS/IoS) để bắt người bơi ở xa.
  - Bổ sung Top-Down Pose Extractor: chạy trích xuất 17 keypoints trên từng vùng crop
    người dưới nước do RF-DETR tìm được (phục vụ PoseC3D, đếm thời gian chìm đầu & vẽ Skeleton).
"""
from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RFDETR_WEIGHTS = PROJECT_ROOT / "weights" / "rfdetr_pool_best.pth"
DEFAULT_YOLO_POSE_WEIGHTS = PROJECT_ROOT / "weights" / "yolov8n-pose.pt"


def _iou_and_ios(box_a: list[float], box_b: list[float]) -> tuple[float, float]:
    x1, y1 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    x2, y2 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    smaller = min(area_a, area_b)
    iou = inter / union if union > 0 else 0.0
    ios = inter / smaller if smaller > 0 else 0.0
    return iou, ios


def merge_detections_nms(dets: list[dict], iou_thresh: float = 0.45, ios_thresh: float = 0.75) -> list[dict]:
    dets_sorted = sorted(dets, key=lambda d: d["conf"], reverse=True)
    kept: list[dict] = []
    for cand in dets_sorted:
        duplicate = False
        for k in kept:
            iou, ios = _iou_and_ios(cand["bbox"], k["bbox"])
            if iou > iou_thresh or ios > ios_thresh:
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
    return kept


class PoolPersonDetector:
    def __init__(
        self,
        backend: str = "auto",
        weights_path: str | Path | None = None,
        conf_threshold: float = 0.25,
        enable_tiling: bool = False,
        tile_grid: tuple[int, int] = (2, 2),
        tile_overlap: float = 0.20,
    ):
        self.conf_threshold = conf_threshold
        self.enable_tiling = enable_tiling
        self.tile_grid = tile_grid
        self.tile_overlap = tile_overlap
        self.backend = "none"
        self.model = None
        self.pose_helper = None
        self._is_custom_rfdetr = False

        self._init_model(backend, weights_path)
        self._init_pose_helper()

    def _init_model(self, backend: str, weights_path: str | Path | None):
        if backend in ("auto", "rfdetr"):
            try:
                from rfdetr import RFDETR, RFDETRLarge
                ckpt = Path(weights_path) if weights_path else DEFAULT_RFDETR_WEIGHTS
                if ckpt.exists():
                    try:
                        base_model = RFDETR.from_checkpoint(str(ckpt), trust_checkpoint=True)
                    except Exception:
                        base_model = RFDETRLarge(pretrain_weights=str(ckpt), num_classes=1, trust_checkpoint=True)
                    self.model = base_model.inference(compile=False)
                    del base_model
                    self._is_custom_rfdetr = True
                    print(f"[Detector] Đã nạp RF-DETR Large (Optimized Pool Predictor): {ckpt}")
                else:
                    base_model = RFDETRLarge()
                    self.model = base_model.inference(compile=False)
                    del base_model
                    print("[Detector] Đã nạp RF-DETR Large (COCO Pretrained - Apache 2.0)")
                self.backend = "rfdetr"
                return
            except ImportError:
                if backend == "rfdetr":
                    raise
                print("[Detector] Chưa cài `rfdetr`, chuyển sang fallback Ultralytics YOLO.")

        from ultralytics import YOLO
        w_path = Path(weights_path) if weights_path else DEFAULT_YOLO_POSE_WEIGHTS
        self.model = YOLO(str(w_path) if w_path.exists() else "yolov8n-pose.pt")
        self.backend = "yolo"
        print(f"[Detector] Đã nạp YOLO fallback ({w_path.name})")

    def _init_pose_helper(self):
        """Khởi tạo bộ trích xuất Top-Down Pose nhẹ cho các crop người do RF-DETR phát hiện."""
        if self.backend != "rfdetr":
            return
        try:
            from ultralytics import YOLO
            w_path = DEFAULT_YOLO_POSE_WEIGHTS
            self.pose_helper = YOLO(str(w_path) if w_path.exists() else "yolov8n-pose.pt")
        except Exception as e:
            print(f"[Detector] Không thể nạp Top-Down Pose helper: {e}")

    def _infer_patch(self, patch_bgr: np.ndarray) -> list[dict]:
        out: list[dict] = []
        if self.backend == "rfdetr":
            from PIL import Image
            rgb = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2RGB)
            preds = self.model.predict(Image.fromarray(rgb), threshold=self.conf_threshold)
            for xyxy, score, cls_id in zip(preds.xyxy, preds.confidence, preds.class_id):
                valid_cls = (int(cls_id) in (0, 1)) if self._is_custom_rfdetr else (int(cls_id) == 1)
                if valid_cls:
                    out.append({
                        "bbox": [float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])],
                        "conf": float(score),
                        "keypoints": None,
                        "kp_conf": None,
                    })
        else:
            results = self.model.predict(
                patch_bgr, conf=self.conf_threshold, iou=0.45, classes=[0], verbose=False
            )
            if results and results[0].boxes is not None:
                res = results[0]
                boxes = res.boxes
                kps = res.keypoints
                has_kp = kps is not None and len(kps) == len(boxes)
                for i in range(len(boxes)):
                    x1, y1, x2, y2 = boxes[i].xyxy[0].cpu().numpy().tolist()
                    score = float(boxes[i].conf[0].cpu().numpy())
                    kp_xy, kp_cf = None, None
                    if has_kp:
                        kd = kps[i].data[0].cpu().numpy()
                        kp_xy = kd[:, :2]
                        kp_cf = kd[:, 2]
                    out.append({
                        "bbox": [float(x1), float(y1), float(x2), float(y2)],
                        "conf": score,
                        "keypoints": kp_xy,
                        "kp_conf": kp_cf,
                    })
        return out

    def detect(self, frame_bgr: np.ndarray) -> list[dict]:
        h, w = frame_bgr.shape[:2]
        all_dets = self._infer_patch(frame_bgr)

        if self.enable_tiling and min(h, w) >= 640:
            rows, cols = self.tile_grid
            tile_w = int(w / (cols - (cols - 1) * self.tile_overlap))
            tile_h = int(h / (rows - (rows - 1) * self.tile_overlap))
            step_x = max(1, int(tile_w * (1.0 - self.tile_overlap)))
            step_y = max(1, int(tile_h * (1.0 - self.tile_overlap)))

            for r in range(rows):
                for c in range(cols):
                    x0 = min(c * step_x, max(0, w - tile_w))
                    y0 = min(r * step_y, max(0, h - tile_h))
                    x1 = min(w, x0 + tile_w)
                    y1 = min(h, y0 + tile_h)

                    tile = frame_bgr[y0:y1, x0:x1]
                    tile_dets = self._infer_patch(tile)
                    for d in tile_dets:
                        bx1, by1, bx2, by2 = d["bbox"]
                        d["bbox"] = [bx1 + x0, by1 + y0, bx2 + x0, by2 + y0]
                        if d["keypoints"] is not None:
                            d["keypoints"] = d["keypoints"] + np.array([x0, y0], dtype=np.float32)
                        all_dets.append(d)

        return merge_detections_nms(all_dets)

    def enrich_pose_for_water_dets(self, frame_bgr: np.ndarray, water_dets: list[dict]):
        """
        Top-Down Pose Estimation: Chỉ chạy trên các vùng crop người trong nước do RF-DETR phát hiện
        để lấy 17 khớp xương phục vụ PoseC3D + Đếm thời gian đầu chìm + Vẽ Skeleton.
        """
        if self.pose_helper is None or not water_dets:
            return

        h, w = frame_bgr.shape[:2]
        for det in water_dets:
            if det.get("keypoints") is not None:
                continue

            x1, y1, x2, y2 = det["bbox"]
            bw, bh = x2 - x1, y2 - y1
            pad_x, pad_y = int(0.20 * bw), int(0.20 * bh)
            cx1, cy1 = max(0, int(x1) - pad_x), max(0, int(y1) - pad_y)
            cx2, cy2 = min(w, int(x2) + pad_x), min(h, int(y2) + pad_y)
            if cx2 - cx1 < 12 or cy2 - cy1 < 12:
                det["keypoints"] = np.zeros((17, 2), dtype=np.float32)
                det["kp_conf"] = np.zeros(17, dtype=np.float32)
                continue

            crop = frame_bgr[cy1:cy2, cx1:cx2]
            res = self.pose_helper.predict(crop, conf=0.08, imgsz=256, verbose=False)
            if res and res[0].keypoints is not None and len(res[0].keypoints) > 0:
                kd = res[0].keypoints.data[0].cpu().numpy()
                kp_xy = kd[:, :2] + np.array([cx1, cy1], dtype=np.float32)
                kp_cf = kd[:, 2].astype(np.float32)
                det["keypoints"] = kp_xy
                det["kp_conf"] = kp_cf
            else:
                det["keypoints"] = np.zeros((17, 2), dtype=np.float32)
                det["kp_conf"] = np.zeros(17, dtype=np.float32)
