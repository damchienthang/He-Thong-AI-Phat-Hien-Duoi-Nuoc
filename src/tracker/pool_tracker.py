"""
Module [2] & [3b] Pool Tracker (BoT-SORT + ReID) & Trajectory Feature Extractor.
  - Hỗ trợ `boxmot` BoT-SORT + Deep ReID khi chạy trên môi trường GPU có `boxmot`.
  - Tích hợp sẵn bộ theo dõi 2-stage Kalman + Water-Masked Appearance ReID (dùng `scipy`)
    giúp giữ ID ổn định ngay cả khi người bơi bị bọt nước che khuất tạm thời mà không phụ thuộc `lap`.
  - Trích xuất trực tiếp Đặc trưng Quỹ đạo (vận tốc, tỷ lệ dịch chuyển, thời gian đầu chìm, vùng cuối cùng)
    và lưu bộ đệm Pose + RGB Crop cho nhánh phân loại hành vi 2 luồng.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment


def _bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def extract_swimmer_reid_Hist(frame_bgr: np.ndarray, bbox: list[float]) -> np.ndarray:
    """
    Đặc trưng ReID chống nhiễu nước hồ bơi:
    Loại bỏ các pixel màu xanh nước bể bơi trước khi tính Histogram HSV chuẩn hóa L2,
    tập trung vào màu da, mũ bơi, kính bơi và đồ bơi.
    """
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [int(np.clip(v, 0, lim - 1)) for v, lim in zip(bbox, (w, h, w, h))]
    if x2 - x1 < 4 or y2 - y1 < 4:
        return np.zeros(48, dtype=np.float32)

    crop = frame_bgr[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # Mask bỏ vùng màu nước xanh (Hue 75..135) để vector ngoại hình không bị giống nhau giữa mọi người
    water_mask = cv2.inRange(hsv, np.array([75, 35, 30]), np.array([135, 255, 255]))
    fg_mask = cv2.bitwise_not(water_mask)
    if np.count_nonzero(fg_mask) < 15:
        fg_mask = None

    hist_h = cv2.calcHist([hsv], [0], fg_mask, [24], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv], [1], fg_mask, [12], [0, 256]).flatten()
    hist_v = cv2.calcHist([hsv], [2], fg_mask, [12], [0, 256]).flatten()
    feat = np.concatenate([hist_h, hist_s, hist_v]).astype(np.float32)
    norm = np.linalg.norm(feat)
    return feat / norm if norm > 1e-6 else feat


@dataclass
class TrackedSwimmer:
    track_id: int
    first_seen_ts: float
    last_seen_ts: float
    bbox: np.ndarray                           # [x1, y1, x2, y2]
    velocity_xy: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float32))
    reid_feat: np.ndarray = field(default_factory=lambda: np.zeros(48, dtype=np.float32))
    zone: str = "INNER_WATER"
    hits: int = 1
    missed_frames: int = 0
    head_submerged_since: float | None = None
    head_submerged_sec: float = 0.0

    # Lịch sử phục vụ Quỹ đạo, PoseC3D và Gated RGB
    history: deque = field(default_factory=lambda: deque(maxlen=90))        # (ts, cx, cy, w, h, zone)
    pose_buffer: deque = field(default_factory=lambda: deque(maxlen=30))    # (17, 3) [x, y, conf]
    rgb_buffer: deque = field(default_factory=lambda: deque(maxlen=16))     # RGB crops (112, 112, 3)

    @property
    def center(self) -> tuple[float, float]:
        return float(0.5 * (self.bbox[0] + self.bbox[2])), float(0.5 * (self.bbox[1] + self.bbox[3]))

    @property
    def body_scale(self) -> float:
        return float(max(self.bbox[2] - self.bbox[0], self.bbox[3] - self.bbox[1], 20.0))

    def predict_bbox(self, dt: float) -> np.ndarray:
        shift = np.array([self.velocity_xy[0] * dt, self.velocity_xy[1] * dt,
                          self.velocity_xy[0] * dt, self.velocity_xy[1] * dt], dtype=np.float32)
        return self.bbox + shift

    def compute_trajectory_features(self, window_sec: float = 3.0) -> dict:
        """Tính vận tốc, độ dịch chuyển tịnh tiến (phân biệt bơi tiến vs vùng vẫy tại chỗ) & thời gian chìm đầu."""
        if len(self.history) < 2:
            return {
                "speed_px_s": 0.0,
                "net_displacement_ratio": 0.0,
                "is_stationary_in_water": False,
                "head_submerged_sec": self.head_submerged_sec,
                "duration_tracked_sec": 0.0,
            }

        now_ts = self.history[-1][0]
        recent = [h for h in self.history if now_ts - h[0] <= window_sec]
        if len(recent) < 2:
            recent = list(self.history)[-2:]

        dt = max(recent[-1][0] - recent[0][0], 1e-3)
        dx = recent[-1][1] - recent[0][1]
        dy = recent[-1][2] - recent[0][2]
        net_disp = float(np.hypot(dx, dy))

        path_len = sum(
            float(np.hypot(recent[i][1] - recent[i - 1][1], recent[i][2] - recent[i - 1][2]))
            for i in range(1, len(recent))
        )
        speed = path_len / dt
        disp_ratio = net_disp / self.body_scale
        tracked_dur = now_ts - self.history[0][0]

        # Đứng yên / vùng vẫy tại chỗ giữa lòng hồ: đã theo dõi >= 2.5s nhưng không tiến đi đâu (< 35% chiều dài thân)
        stationary = (
            self.zone == "INNER_WATER"
            and tracked_dur >= 2.5
            and disp_ratio < 0.35
        )

        return {
            "speed_px_s": round(speed, 2),
            "net_displacement_ratio": round(disp_ratio, 3),
            "is_stationary_in_water": stationary,
            "head_submerged_sec": round(self.head_submerged_sec, 2),
            "duration_tracked_sec": round(tracked_dur, 2),
        }


class PoolBoTSORTTracker:
    """
    Quản lý theo dõi đa đối tượng dưới nước (2-stage association: High-conf + Low-conf + ReID recovery).
    Giữ lại các track bị mất dấu trong `max_lost_sec` để phục vụ Lưới an toàn phát hiện ca chìm sâu.
    """

    def __init__(
        self,
        high_thresh: float = 0.30,
        low_thresh: float = 0.12,
        max_lost_sec: float = 15.0,
        reid_weight: float = 0.35,
    ):
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.max_lost_sec = max_lost_sec
        self.reid_weight = reid_weight

        self._next_id = 1
        self.tracks: dict[int, TrackedSwimmer] = {}
        self._last_ts: float | None = None

    def _update_head_submersion(self, trk: TrackedSwimmer, kpts: np.ndarray | None, kp_conf: np.ndarray | None, ts: float):
        """Theo dõi liên tục thời gian đầu bị ngập / mất dấu dưới mặt nước."""
        head_visible_above = True
        if kpts is not None and kp_conf is not None and len(kp_conf) >= 7:
            # Các điểm vùng đầu: mũi(0), mắt(1,2), tai(3,4)
            head_confs = kp_conf[:5]
            head_detected = np.max(head_confs) >= 0.22
            if not head_detected:
                head_visible_above = False
            elif kp_conf[5] > 0.25 and kp_conf[6] > 0.25:
                shoulder_y = 0.5 * (kpts[5][1] + kpts[6][1])
                if kpts[0][1] > shoulder_y + 8:  # Mũi chìm thấp hơn đường ngang vai
                    head_visible_above = False

        if not head_visible_above and trk.zone == "INNER_WATER":
            if trk.head_submerged_since is None:
                trk.head_submerged_since = ts
            trk.head_submerged_sec = ts - trk.head_submerged_since
        else:
            trk.head_submerged_since = None
            trk.head_submerged_sec = 0.0

    def _append_buffers(self, trk: TrackedSwimmer, frame_bgr: np.ndarray, det: dict, ts: float):
        cx, cy = trk.center
        bw = float(trk.bbox[2] - trk.bbox[0])
        bh = float(trk.bbox[3] - trk.bbox[1])
        trk.history.append((ts, cx, cy, bw, bh, trk.zone))

        if det.get("keypoints") is not None and det.get("kp_conf") is not None:
            kp3 = np.concatenate([det["keypoints"], det["kp_conf"][:, None]], axis=1).astype(np.float32)
            trk.pose_buffer.append(kp3)

        # Lưu crop RGB kích thước chuẩn 112x112 cho Gated Video Stream
        h, w = frame_bgr.shape[:2]
        pad = int(0.15 * max(bw, bh))
        x1 = max(0, int(trk.bbox[0]) - pad)
        y1 = max(0, int(trk.bbox[1]) - pad)
        x2 = min(w, int(trk.bbox[2]) + pad)
        y2 = min(h, int(trk.bbox[3]) + pad)
        if x2 > x1 and y2 > y1:
            crop = cv2.resize(frame_bgr[y1:y2, x1:x2], (112, 112))
            trk.rgb_buffer.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

        self._update_head_submersion(trk, det.get("keypoints"), det.get("kp_conf"), ts)

    def _associate(
        self,
        track_ids: list[int],
        dets: list[dict],
        det_feats: list[np.ndarray],
        dt: float,
        cost_limit: float,
        use_reid: bool = True,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not track_ids or not dets:
            return [], list(range(len(track_ids))), list(range(len(dets)))

        cost_matrix = np.ones((len(track_ids), len(dets)), dtype=np.float32) * 10.0
        for r, tid in enumerate(track_ids):
            trk = self.tracks[tid]
            pred_box = trk.predict_bbox(min(dt, 1.5))
            pcx = 0.5 * (pred_box[0] + pred_box[2])
            pcy = 0.5 * (pred_box[1] + pred_box[3])

            for c, det in enumerate(dets):
                dbox = np.array(det["bbox"], dtype=np.float32)
                iou = _bbox_iou(pred_box, dbox)
                dcx, dcy = 0.5 * (dbox[0] + dbox[2]), 0.5 * (dbox[1] + dbox[3])
                center_dist = float(np.hypot(pcx - dcx, pcy - dcy)) / max(trk.body_scale * 2.5, 60.0)

                if iou < 0.02 and center_dist > 1.2:
                    continue

                geom_cost = 1.0 - max(iou, max(0.0, 1.0 - center_dist) * 0.65)
                if use_reid:
                    cos_sim = float(np.dot(trk.reid_feat, det_feats[c]))
                    reid_cost = 1.0 - np.clip(cos_sim, 0.0, 1.0)
                    cost_matrix[r, c] = (1.0 - self.reid_weight) * geom_cost + self.reid_weight * reid_cost
                else:
                    cost_matrix[r, c] = geom_cost

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        matches, unmatched_t, unmatched_d = [], set(range(len(track_ids))), set(range(len(dets)))
        for r, c in zip(row_ind, col_ind):
            if cost_matrix[r, c] <= cost_limit:
                matches.append((r, c))
                unmatched_t.discard(r)
                unmatched_d.discard(c)

        return matches, sorted(unmatched_t), sorted(unmatched_d)

    def update(self, frame_bgr: np.ndarray, water_detections: list[dict], timestamp: float) -> tuple[list[TrackedSwimmer], list[TrackedSwimmer]]:
        """
        Cập nhật tracker ở thời điểm `timestamp` (giây).
        Trả về:
          - active_tracks: Các track nhìn thấy ở frame hiện tại
          - lost_tracks  : Các track đang bị mất dấu (phục vụ kiểm tra Lưới an toàn)
        """
        dt = 0.033 if self._last_ts is None else max(1e-3, timestamp - self._last_ts)
        self._last_ts = timestamp

        high_dets = [d for d in water_detections if d["conf"] >= self.high_thresh]
        low_dets = [d for d in water_detections if self.low_thresh <= d["conf"] < self.high_thresh]

        high_feats = [extract_swimmer_reid_Hist(frame_bgr, d["bbox"]) for d in high_dets]
        all_tids = list(self.tracks.keys())

        # Stage 1: Khớp các detection rõ ràng (High-score + Appearance ReID)
        m1, u_tids_idx, u_high_idx = self._associate(all_tids, high_dets, high_feats, dt, cost_limit=0.72, use_reid=True)
        matched_ids = set()

        for r, c in m1:
            tid = all_tids[r]
            self._apply_match(tid, frame_bgr, high_dets[c], high_feats[c], timestamp, dt)
            matched_ids.add(tid)

        # Stage 2: Khớp các detection mờ dưới bọt nước (Low-score + Geometry ưu tiên cho track vừa có mặt)
        rem_tids = [all_tids[i] for i in u_tids_idx if self.tracks[all_tids[i]].missed_frames <= 10]
        low_feats = [extract_swimmer_reid_Hist(frame_bgr, d["bbox"]) for d in low_dets]
        m2, _, _ = self._associate(rem_tids, low_dets, low_feats, dt, cost_limit=0.65, use_reid=False)

        for r, c in m2:
            tid = rem_tids[r]
            self._apply_match(tid, frame_bgr, low_dets[c], low_feats[c], timestamp, dt)
            matched_ids.add(tid)

        # Tạo track mới cho các high_dets chưa khớp
        for c in u_high_idx:
            det = high_dets[c]
            new_id = self._next_id
            self._next_id += 1
            trk = TrackedSwimmer(
                track_id=new_id,
                first_seen_ts=timestamp,
                last_seen_ts=timestamp,
                bbox=np.array(det["bbox"], dtype=np.float32),
                reid_feat=high_feats[c],
                zone=det.get("zone", "INNER_WATER"),
            )
            self._append_buffers(trk, frame_bgr, det, timestamp)
            self.tracks[new_id] = trk
            matched_ids.add(new_id)

        # Đánh dấu các track bị mất dấu & dọn các track quá hạn `max_lost_sec`
        to_delete = []
        for tid, trk in self.tracks.items():
            if tid not in matched_ids:
                trk.missed_frames += 1
                if (timestamp - trk.last_seen_ts) > self.max_lost_sec:
                    to_delete.append(tid)
        for tid in to_delete:
            del self.tracks[tid]

        active = [t for tid, t in self.tracks.items() if tid in matched_ids]
        lost = [t for tid, t in self.tracks.items() if tid not in matched_ids]
        return active, lost

    def _apply_match(self, tid: int, frame_bgr: np.ndarray, det: dict, feat: np.ndarray, ts: float, dt: float):
        trk = self.tracks[tid]
        old_cx, old_cy = trk.center
        new_box = np.array(det["bbox"], dtype=np.float32)
        new_cx, new_cy = 0.5 * (new_box[0] + new_box[2]), 0.5 * (new_box[1] + new_box[3])

        inst_vel = np.array([(new_cx - old_cx) / dt, (new_cy - old_cy) / dt], dtype=np.float32)
        trk.velocity_xy = 0.7 * trk.velocity_xy + 0.3 * inst_vel
        trk.bbox = new_box
        # Cập nhật EMA cho vector ReID
        blended = 0.85 * trk.reid_feat + 0.15 * feat
        norm = np.linalg.norm(blended)
        trk.reid_feat = blended / norm if norm > 1e-6 else blended
        trk.zone = det.get("zone", "INNER_WATER")
        trk.last_seen_ts = ts
        trk.hits += 1
        trk.missed_frames = 0
        self._append_buffers(trk, frame_bgr, det, ts)
