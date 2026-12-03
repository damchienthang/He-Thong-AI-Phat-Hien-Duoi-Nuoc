"""
Module [5] Safety Net (Lưới an toàn bằng luật kết hợp kiểu HOẶC với Deep Learning).
Tăng tối đa Recall (không bỏ sót người chìm), đồng thời chống báo động giả do ID-Switch:
  - Luật 1: ID xác thực biến mất tại `INNER_WATER` > N giây, KHÔNG đi qua `EDGE`,
            VÀ KHÔNG có ID mới trồi lên trong bán kính R quanh điểm biến mất.
  - Luật 2: Đầu ngập liên tục dưới mặt nước tại `INNER_WATER` vượt ngưỡng an toàn.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from src.tracker.pool_tracker import TrackedSwimmer


@dataclass
class SafetyAlert:
    track_id: int
    level: str            # "WARNING" (Vàng) | "CRITICAL" (Đỏ)
    rule_name: str
    risk_score: float
    reason: str
    bbox: list[float]


class PoolSafetyNet:
    def __init__(
        self,
        min_confirm_hits: int = 8,
        disappear_warn_sec: float = 4.0,
        disappear_crit_sec: float = 7.5,
        submerge_warn_sec: float = 5.0,
        submerge_crit_sec: float = 9.0,
        reappear_radius_mult: float = 2.2,
    ):
        self.min_confirm_hits = min_confirm_hits
        self.disappear_warn_sec = disappear_warn_sec
        self.disappear_crit_sec = disappear_crit_sec
        self.submerge_warn_sec = submerge_warn_sec
        self.submerge_crit_sec = submerge_crit_sec
        self.reappear_radius_mult = reappear_radius_mult
        self._suppressed_lost_ids: set[int] = set()

    def _has_reappeared_nearby(self, lost_trk: TrackedSwimmer, active_tracks: list[TrackedSwimmer]) -> bool:
        """
        Chống bẫy ID-Switch:
        Nếu có 1 track mới xuất hiện sau thời điểm `lost_trk` biến mất (hoặc trồi lên gần đó)
        trong bán kính R = reappear_radius_mult * body_scale -> coi như cùng 1 người vừa lặn lên.
        """
        lx, ly = lost_trk.center
        radius = max(80.0, self.reappear_radius_mult * lost_trk.body_scale)

        for act in active_tracks:
            if act.first_seen_ts >= (lost_trk.last_seen_ts - 0.8):
                ax, ay = act.center
                if float(np.hypot(ax - lx, ay - ly)) <= radius:
                    return True
        return False

    def evaluate(
        self,
        active_tracks: list[TrackedSwimmer],
        lost_tracks: list[TrackedSwimmer],
        timestamp: float,
    ) -> tuple[dict[int, SafetyAlert], list[SafetyAlert]]:
        """
        Trả về:
          - active_alerts: dict[track_id -> SafetyAlert] cho các người đang còn thấy trên màn hình
          - lost_alerts  : danh sách cảnh báo cho các vị trí người đã chìm/mất dấu giữa hồ
        """
        active_alerts: dict[int, SafetyAlert] = {}
        lost_alerts: list[SafetyAlert] = []

        # 1. Kiểm tra đầu chìm kéo dài cho người đang active
        for trk in active_tracks:
            if trk.hits < self.min_confirm_hits or trk.zone != "INNER_WATER":
                continue

            sub_s = trk.head_submerged_sec
            if sub_s >= self.submerge_crit_sec:
                active_alerts[trk.track_id] = SafetyAlert(
                    track_id=trk.track_id,
                    level="CRITICAL",
                    rule_name="HEAD_SUBMERGED",
                    risk_score=0.92,
                    reason=f"Lưới an toàn: Đầu chìm dưới mặt nước {sub_s:.1f}s liên tục",
                    bbox=trk.bbox.tolist(),
                )
            elif sub_s >= self.submerge_warn_sec:
                active_alerts[trk.track_id] = SafetyAlert(
                    track_id=trk.track_id,
                    level="WARNING",
                    rule_name="HEAD_SUBMERGED",
                    risk_score=0.60,
                    reason=f"Lưới an toàn: Đầu dưới nước {sub_s:.1f}s (đang theo dõi)",
                    bbox=trk.bbox.tolist(),
                )

        # 2. Kiểm tra biến mất bất thường giữa lòng hồ (lost_tracks)
        for ltrk in lost_tracks:
            if ltrk.track_id in self._suppressed_lost_ids:
                continue
            # Bỏ qua nhiễu ngắn hạn hoặc người đã đi ra vùng Mép hồ (EDGE) để lên bờ
            if ltrk.hits < self.min_confirm_hits or ltrk.zone != "INNER_WATER":
                continue

            if self._has_reappeared_nearby(ltrk, active_tracks):
                self._suppressed_lost_ids.add(ltrk.track_id)
                continue

            lost_sec = timestamp - ltrk.last_seen_ts
            if lost_sec >= self.disappear_crit_sec:
                lost_alerts.append(
                    SafetyAlert(
                        track_id=ltrk.track_id,
                        level="CRITICAL",
                        rule_name="MID_POOL_VANISHED",
                        risk_score=0.95,
                        reason=f"KHẨN CẤP: Mất dấu giữa lòng hồ {lost_sec:.1f}s (nghi chìm đáy)",
                        bbox=ltrk.bbox.tolist(),
                    )
                )
            elif lost_sec >= self.disappear_warn_sec:
                lost_alerts.append(
                    SafetyAlert(
                        track_id=ltrk.track_id,
                        level="WARNING",
                        rule_name="MID_POOL_VANISHED",
                        risk_score=0.65,
                        reason=f"Cảnh báo: Mất dấu giữa lòng hồ {lost_sec:.1f}s",
                        bbox=ltrk.bbox.tolist(),
                    )
                )

        return active_alerts, lost_alerts
