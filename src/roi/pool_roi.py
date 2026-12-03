"""
Module [0] Pool ROI Masking: Phân vùng không gian hồ bơi thành 3 khu vực:
  - DECK        : Bờ khô (ngoài mặt nước -> loại bỏ 100% người đi trên bờ)
  - EDGE        : Mép hồ (sát thành bể -> người bám thành bể hoặc đang lên/xuống hồ)
  - INNER_WATER : Lòng hồ (giữa mặt nước -> khu vực giám sát đuối nước & Lưới an toàn)

Hỗ trợ:
  1. Đa giác cố định (Polygon JSON) cho camera lắp cố định + công cụ click chuột vẽ ROI.
  2. Tự động nhận diện mặt nước (Auto Water Segmentation) bằng HSV + Distance Transform
     khi test trên video/ảnh bất kỳ chưa cấu hình đa giác.
"""
from __future__ import annotations

import argparse
import json
from enum import Enum
from pathlib import Path
import cv2
import numpy as np


class PoolZone(str, Enum):
    DECK = "DECK"
    EDGE = "EDGE"
    INNER_WATER = "INNER_WATER"


class PoolROIManager:
    def __init__(
        self,
        polygon: list[tuple[float, float]] | None = None,
        normalized: bool = False,
        edge_margin_ratio: float = 0.06,
        auto_water_fallback: bool = True,
    ):
        """
        Args:
            polygon: Danh sách tọa độ [(x, y), ...] bao quanh mặt nước (pixel hoặc tỷ lệ 0..1 nếu normalized=True).
            normalized: True nếu tọa độ nằm trong khoảng [0, 1] (vẽ trực tiếp từ trình duyệt Web).
            edge_margin_ratio: Độ rộng dải "Mép hồ" tính theo tỷ lệ cạnh ngắn khung hình (mặc định 6%).
            auto_water_fallback: Tự động tách mặt nước bằng màu sắc nếu chưa cung cấp polygon.
        """
        self.normalized = normalized
        if polygon:
            self.polygon = [(float(pt[0]), float(pt[1])) if normalized else (int(pt[0]), int(pt[1])) for pt in polygon]
        else:
            self.polygon = None
        self.edge_margin_ratio = edge_margin_ratio
        self.auto_water_fallback = auto_water_fallback

        self._cached_shape: tuple[int, int] | None = None
        self._water_mask: np.ndarray | None = None
        self._dist_to_edge: np.ndarray | None = None
        self._edge_px: float = 30.0

    @classmethod
    def from_json(cls, json_path: str | Path, **kwargs) -> "PoolROIManager":
        path = Path(json_path)
        if not path.exists():
            return cls(polygon=None, **kwargs)
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            polygon=data.get("water_polygon"),
            normalized=bool(data.get("normalized", False)),
            edge_margin_ratio=data.get("edge_margin_ratio", 0.06),
            **kwargs,
        )

    def save_json(self, json_path: str | Path):
        path = Path(json_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "water_polygon": self.polygon,
            "normalized": self.normalized,
            "edge_margin_ratio": self.edge_margin_ratio,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def set_polygon(self, polygon: list[tuple[float, float]] | None, normalized: bool = True):
        if polygon and len(polygon) >= 3:
            self.normalized = normalized
            self.polygon = [(float(p[0]), float(p[1])) if normalized else (int(p[0]), int(p[1])) for p in polygon]
        else:
            self.polygon = None
            self.normalized = False
        self._cached_shape = None
        self._water_mask = None
        self._dist_to_edge = None

    def _build_polygon_masks(self, h: int, w: int):
        mask = np.zeros((h, w), dtype=np.uint8)
        if self.normalized:
            pts = np.array([[int(round(px * w)), int(round(py * h))] for px, py in self.polygon], dtype=np.int32)
        else:
            pts = np.array(self.polygon, dtype=np.int32)
        pts = pts.reshape((-1, 1, 2))
        cv2.fillPoly(mask, [pts], 255)
        self._water_mask = mask
        self._dist_to_edge = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        self._edge_px = max(15.0, min(h, w) * self.edge_margin_ratio)
        self._cached_shape = (h, w)

    def _estimate_auto_water_mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Tự động ước lượng mặt nước hồ bơi khi chưa có Polygon cố định."""
        h, w = frame_bgr.shape[:2]
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        # Dải màu xanh lam / xanh ngọc / xanh dương phản chiếu của nước bể bơi
        lower_water = np.array([70, 20, 25], dtype=np.uint8)
        upper_water = np.array([138, 255, 255], dtype=np.uint8)
        raw_mask = cv2.inRange(hsv, lower_water, upper_water)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        closed = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=1)

        # Giữ lại các vùng liên thông đủ lớn (> 5% diện tích ảnh) và lấp lỗ hổng (người đang bơi bên trong)
        contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        clean_mask = np.zeros((h, w), dtype=np.uint8)
        min_area = 0.05 * h * w
        for cnt in contours:
            if cv2.contourArea(cnt) >= min_area:
                hull = cv2.convexHull(cnt)
                cv2.fillPoly(clean_mask, [hull], 255)

        return clean_mask

    def update_frame(self, frame_bgr: np.ndarray):
        """Cập nhật mask theo frame hiện tại (cực nhẹ nếu dùng Polygon cố định)."""
        h, w = frame_bgr.shape[:2]
        if self.polygon and len(self.polygon) >= 3:
            if self._cached_shape != (h, w) or self._water_mask is None:
                self._build_polygon_masks(h, w)
        elif self.auto_water_fallback:
            mask = self._estimate_auto_water_mask(frame_bgr)
            self._water_mask = mask
            self._dist_to_edge = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
            self._edge_px = max(15.0, min(h, w) * self.edge_margin_ratio)
            self._cached_shape = (h, w)

    def classify_point(self, x: float, y: float) -> PoolZone:
        """Phân loại 1 điểm tọa độ thuộc Bờ khô, Mép hồ hay Lòng hồ."""
        if self._water_mask is None or self._dist_to_edge is None:
            return PoolZone.INNER_WATER

        h, w = self._water_mask.shape[:2]
        ix = int(np.clip(round(x), 0, w - 1))
        iy = int(np.clip(round(y), 0, h - 1))

        if self._water_mask[iy, ix] == 0:
            return PoolZone.DECK

        if float(self._dist_to_edge[iy, ix]) <= self._edge_px:
            return PoolZone.EDGE

        return PoolZone.INNER_WATER

    def classify_bbox(self, bbox_xyxy: list[float] | np.ndarray) -> PoolZone:
        """
        Xác định vùng của 1 người dựa trên điểm trọng tâm phần thân dưới / tâm bbox.
        Người đứng trên bờ có chân (đáy bbox) nằm trên DECK -> loại bỏ chính xác.
        """
        x1, y1, x2, y2 = bbox_xyxy[:4]
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        bottom_y = y1 + 0.82 * (y2 - y1)

        center_zone = self.classify_point(cx, cy)
        foot_zone = self.classify_point(cx, bottom_y)

        # Nếu cả tâm và phần chân đều ở ngoài mặt nước -> chắc chắn trên bờ khô
        if center_zone == PoolZone.DECK and foot_zone == PoolZone.DECK:
            return PoolZone.DECK
        # Nếu phần chân đứng trên bờ khô và thân người cao thẳng đứng -> người đứng sát mép bờ
        if foot_zone == PoolZone.DECK and (y2 - y1) > 1.35 * (x2 - x1):
            return PoolZone.DECK
        if center_zone == PoolZone.EDGE or foot_zone == PoolZone.EDGE:
            return PoolZone.EDGE
        return PoolZone.INNER_WATER

    def filter_water_detections(self, detections: list[dict]) -> tuple[list[dict], list[dict]]:
        """
        Tách danh sách detections thành:
          - water_dets: Người trong hồ (INNER_WATER hoặc EDGE) -> đưa tiếp vào Tracking & Behavior
          - deck_dets : Người trên bờ khô (DECK) -> loại khỏi luồng cảnh báo đuối nước
        """
        water_dets, deck_dets = [], []
        for det in detections:
            zone = self.classify_bbox(det["bbox"])
            det["zone"] = zone.value
            if zone == PoolZone.DECK:
                deck_dets.append(det)
            else:
                water_dets.append(det)
        return water_dets, deck_dets

    def draw_overlay(self, frame_bgr: np.ndarray, alpha: float = 0.28) -> np.ndarray:
        """Làm dịu vùng Bờ khô (DECK) bên ngoài và kẻ đường biên mảnh cho Mép hồ & Lòng hồ."""
        if self._water_mask is None or self._dist_to_edge is None:
            return frame_bgr

        vis = frame_bgr.copy()
        deck_dim = (frame_bgr * 0.62).astype(np.uint8)
        deck_mask = self._water_mask == 0
        vis[deck_mask] = cv2.addWeighted(frame_bgr, 1.0 - alpha, deck_dim, alpha, 0)[deck_mask]

        # Viền ngoài mặt nước (ranh giới Mép hồ / Bờ khô)
        outer_cnts, _ = cv2.findContours(self._water_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, outer_cnts, -1, (220, 226, 230), 1, cv2.LINE_AA)

        # Viền trong Lòng hồ (ranh giới INNER_WATER)
        inner_u8 = ((self._dist_to_edge > self._edge_px).astype(np.uint8)) * 255
        inner_cnts, _ = cv2.findContours(inner_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, inner_cnts, -1, (140, 150, 158), 1, cv2.LINE_AA)
        return vis


def interactive_calibrate(source_path: str, output_json: str):
    """Mở cửa sổ click chuột chọn các đỉnh mặt nước hồ bơi và lưu ra file JSON."""
    cap = cv2.VideoCapture(source_path)
    ret, frame = cap.read()
    cap.release()
    if not ret or frame is None:
        frame = cv2.imread(source_path)
    if frame is None:
        raise RuntimeError(f"Không thể đọc ảnh/video từ: {source_path}")

    points: list[tuple[int, int]] = []
    win_name = "Pool ROI Calibration (Click: Them dinh | Z: Xoa dinh cuoi | S: Luu | Q: Thoat)"

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))

    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win_name, on_mouse)

    while True:
        canvas = frame.copy()
        for idx, pt in enumerate(points):
            cv2.circle(canvas, pt, 5, (0, 255, 255), -1)
            cv2.putText(canvas, str(idx + 1), (pt[0] + 6, pt[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        if len(points) >= 2:
            cv2.polylines(canvas, [np.array(points, dtype=np.int32)], isClosed=(len(points) >= 3),
                          color=(0, 220, 0), thickness=2)

        cv2.imshow(win_name, canvas)
        key = cv2.waitKey(20) & 0xFF
        if key in (ord("z"), ord("Z")) and points:
            points.pop()
        elif key in (ord("s"), ord("S")) and len(points) >= 3:
            mgr = PoolROIManager(polygon=points)
            mgr.save_json(output_json)
            print(f"[OK] Đã lưu Pool ROI ({len(points)} đỉnh) tại: {output_json}")
            break
        elif key in (ord("q"), ord("Q"), 27):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Công cụ vẽ đa giác mặt nước Pool ROI")
    parser.add_argument("--source", type=str, required=True, help="Đường dẫn video hoặc ảnh camera hồ bơi")
    parser.add_argument("--output", type=str, default="weights/pool_roi.json", help="Đường dẫn lưu file JSON ROI")
    args = parser.parse_args()
    interactive_calibrate(args.source, args.output)
