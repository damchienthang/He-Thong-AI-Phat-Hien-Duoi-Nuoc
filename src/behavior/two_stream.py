"""
Module [3a], [3c] & [4] Two-Stream Gated Behavior Classifier + Late Fusion.
  - Hỗ trợ cả 2 chế độ:
      1. Chuỗi Video / Camera (Temporal Multi-frame): PoseC3D 3D-Heatmap + Gated RGB Video + Quỹ đạo BoT-SORT.
      2. Ảnh đơn lẻ / Khung hình đầu tiên (Instant Single-frame): Phân tích tức thì tư thế giải phẫu học,
         độ ngập vùng đầu trong lòng hồ và mật độ bọt sóng vùng vẫy quanh cơ thể.
"""
from __future__ import annotations

from pathlib import Path
import math
import cv2
import joblib
import numpy as np
import torch
import torch.nn as nn
from src.behavior.features import (
    DINOv2CropEncoder,
    estimate_foam_turbulence,
    extract_pose_feature_vector,
)
from src.tracker.pool_tracker import TrackedSwimmer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BEHAVIOR_CLF_WEIGHTS = PROJECT_ROOT / "weights" / "behavior_classifier.joblib"
POSEC3D_WEIGHTS = PROJECT_ROOT / "weights" / "posec3d_pool_best.pth"
RGB_VIDEO_WEIGHTS = PROJECT_ROOT / "weights" / "rgb_video_pool_best.pth"


def _calibrate_to_ui_risk(p_ml: float, tau: float) -> float:
    """Ánh xạ đơn điệu xác suất ML sang thang điểm UI [0..1] sao cho 0.35=Cảnh báo, 0.55=Nguy hiểm (tau)."""
    t = float(np.clip(tau, 0.15, 0.90))
    xp = [0.0, 0.55 * t, t, 1.0]
    fp = [0.02, 0.35, 0.55, 0.96]
    return float(np.interp(float(np.clip(p_ml, 0.0, 1.0)), xp, fp))


def build_pose_heatmap_volume(
    pose_seq: list[np.ndarray],
    bbox: np.ndarray,
    target_t: int = 16,
    heatmap_hw: int = 32,
    sigma: float = 1.8,
) -> torch.Tensor:
    vol = np.zeros((17, target_t, heatmap_hw, heatmap_hw), dtype=np.float32)
    if not pose_seq:
        return torch.from_numpy(vol)

    idxs = np.linspace(0, len(pose_seq) - 1, target_t).astype(int)
    x1, y1, x2, y2 = bbox
    bw = max(float(x2 - x1), 10.0)
    bh = max(float(y2 - y1), 10.0)

    yy, xx = np.mgrid[0:heatmap_hw, 0:heatmap_hw]
    denom = 2.0 * (sigma ** 2)

    for t_out, src_i in enumerate(idxs):
        kpts = pose_seq[src_i]
        for k in range(min(17, len(kpts))):
            kx, ky, kc = float(kpts[k, 0]), float(kpts[k, 1]), float(kpts[k, 2])
            if kc < 0.12:
                continue
            gx = np.clip((kx - x1) / bw * (heatmap_hw - 1), 0, heatmap_hw - 1)
            gy = np.clip((ky - y1) / bh * (heatmap_hw - 1), 0, heatmap_hw - 1)
            vol[k, t_out] = kc * np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / denom)

    return torch.from_numpy(vol)


class PoseC3DNet(nn.Module):
    def __init__(self, in_channels: int = 17, num_classes: int = 2):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv3d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 2, 2)),
            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(2, 2, 2)),
            nn.Conv3d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d((1, 1, 1)),
        )
        self.head = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x).flatten(1))


class TwoStreamBehaviorAnalyzer:
    def __init__(self, gate_threshold: float = 0.25, device: str | None = None, preload_rgb: bool = True):
        self.gate_threshold = gate_threshold
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.clf_bundle: dict | None = None
        self.dinov2_encoder: DINOv2CropEncoder | None = None
        self.ml_enabled: bool = False
        self.pose_net: PoseC3DNet | None = None
        self.rgb_net: nn.Module | None = None
        self._preload_rgb = preload_rgb
        self._load_trained_streams()

    def _load_trained_streams(self):
        if BEHAVIOR_CLF_WEIGHTS.exists():
            try:
                self.clf_bundle = joblib.load(BEHAVIOR_CLF_WEIGHTS)
                self.ml_enabled = True
                print(
                    f"[Behavior] Đã nạp Two-Stream ML Classifier: {BEHAVIOR_CLF_WEIGHTS.name} "
                    f"(tau={self.clf_bundle.get('tau', 0.55):.3f}, w_rgb={self.clf_bundle.get('w_rgb', 0.6):.2f})"
                )
                if self._preload_rgb:
                    try:
                        self.dinov2_encoder = DINOv2CropEncoder(
                            model_name=self.clf_bundle.get("backbone", "facebook/dinov2-small"),
                            device=str(self.device),
                        )
                        print("[Behavior] Đã nạp backbone DINOv2-small cho nhánh Gated RGB.")
                    except Exception as e:
                        print(f"[Behavior] Không thể nạp DINOv2-small, dùng Pose ML + quy tắc: {e}")
            except Exception as e:
                print(f"[Behavior] Không thể nạp {BEHAVIOR_CLF_WEIGHTS.name}: {e}")
                self.clf_bundle = None
                self.ml_enabled = False

        if POSEC3D_WEIGHTS.exists():
            self.pose_net = PoseC3DNet().to(self.device)
            ckpt = torch.load(POSEC3D_WEIGHTS, map_location=self.device, weights_only=False)
            state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
            self.pose_net.load_state_dict(state)
            self.pose_net.eval()

        if RGB_VIDEO_WEIGHTS.exists():
            try:
                from torchvision.models.video import r3d_18
                model = r3d_18(weights=None)
                model.fc = nn.Linear(model.fc.in_features, 2)
                ckpt = torch.load(RGB_VIDEO_WEIGHTS, map_location=self.device, weights_only=False)
                state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
                model.load_state_dict(state)
                self.rgb_net = model.to(self.device).eval()
            except Exception as e:
                print(f"[Behavior] Không thể nạp RGB Video model: {e}")

    @staticmethod
    def _estimate_foam_turbulence(rgb_crop: np.ndarray) -> float:
        """Đo tỷ lệ bọt trắng sủi mạnh quanh nửa trên cơ thể (dấu hiệu đập nước vùng vẫy từ kênh RGB)."""
        return estimate_foam_turbulence(rgb_crop)

    def _evaluate_posture_and_motion(self, trk: TrackedSwimmer, traj: dict) -> tuple[float, str, list[str]]:
        """
        Trả về (risk_score, action_label, reasons) hoạt động chuẩn ngay từ frame đầu tiên (ảnh lẻ)
        và càng chính xác hơn khi có chuỗi lịch sử nhiều frame (video/camera).
        """
        reasons: list[str] = []
        score = 0.08

        bw = max(float(trk.bbox[2] - trk.bbox[0]), 1.0)
        bh = max(float(trk.bbox[3] - trk.bbox[1]), 1.0)
        aspect_w_over_h = bw / bh
        is_multi_frame = len(trk.history) >= 4

        # 1. Phân tích tư thế từ Pose Buffer (hoạt động ngay cả khi len == 1!)
        has_pose = len(trk.pose_buffer) >= 1
        hands_above_head = False
        hands_above_shoulder = False
        head_visible = False
        head_below_shoulder = False
        shoulder_tilt_deg = 0.0
        has_shoulders = False
        visible_kpts_count = 0

        if has_pose:
            kp = trk.pose_buffer[-1]  # (17, 3)
            visible_kpts_count = int(np.sum(kp[:, 2] > 0.20))
            head_visible = bool(np.max(kp[:5, 2]) > 0.22)
            has_shoulders = bool(kp[5, 2] > 0.22 and kp[6, 2] > 0.22)

            if has_shoulders:
                sh_y = 0.5 * (kp[5, 1] + kp[6, 1])
                shoulder_tilt_deg = abs(math.degrees(math.atan2(kp[6, 1] - kp[5, 1], kp[6, 0] - kp[5, 0])))
                if shoulder_tilt_deg > 90:
                    shoulder_tilt_deg = 180.0 - shoulder_tilt_deg

                if kp[0, 2] > 0.22 and kp[0, 1] > sh_y + 0.06 * bh:
                    head_below_shoulder = True

                for w_idx in (9, 10):
                    if kp[w_idx, 2] > 0.20 and kp[w_idx, 1] < sh_y - 0.08 * bh:
                        hands_above_shoulder = True

            if head_visible:
                head_y = float(np.min([kp[i, 1] for i in range(5) if kp[i, 2] > 0.22]))
                for w_idx in (9, 10):
                    if kp[w_idx, 2] > 0.20 and kp[w_idx, 1] < head_y - 6.0:
                        hands_above_head = True

        # 2. Phân tích ngữ cảnh RGB (bọt nước sủi quanh đầu/tay)
        foam_ratio = 0.0
        if len(trk.rgb_buffer) >= 1:
            foam_ratio = self._estimate_foam_turbulence(trk.rgb_buffer[-1])

        # 3. Kiểm tra các mẫu BƠI AN TOÀN rõ ràng
        # Mẫu A: Nằm ngang lướt nước ổn định (bơi sải, bơi ếch, dùng ván bơi) và không giơ tay cầu cứu
        if aspect_w_over_h >= 1.28 and not hands_above_head:
            if not is_multi_frame or traj["net_displacement_ratio"] >= 0.35:
                return 0.08, "Đang bơi ổn định", ["Tư thế thân người lướt ngang ổn định trên mặt nước"]

        # Mẫu B: Đầu ngẩng cao trên vai, vai cân bằng ngang, không vung tay qua đầu
        if head_visible and has_shoulders and not head_below_shoulder and shoulder_tilt_deg < 24 and not hands_above_head:
            if not traj["is_stationary_in_water"]:
                return 0.09, "Hoạt động an toàn", ["Đầu nổi ổn định trên mực vai, hai vai cân bằng"]

        # 4. Tích lũy các dấu hiệu NGUY HIỂM / ĐUỐI NƯỚC
        if hands_above_head:
            score += 0.52
            reasons.append("Cánh tay giơ cao vượt quá đầu (dấu hiệu vẫy gọi / chới với)")
        elif hands_above_shoulder and (shoulder_tilt_deg > 25 or not head_visible):
            score += 0.32
            reasons.append("Tay quẫy cao trên vai kèm tư thế mất thăng bằng")

        if head_below_shoulder:
            score += 0.38
            reasons.append("Vùng đầu chìm thấp hơn đường ngang vai")
        elif not head_visible and trk.zone == "INNER_WATER" and aspect_w_over_h < 1.22:
            # Không nằm ngang bơi lướt mà toàn bộ vùng đầu/mặt bị ngập mất dưới lòng hồ
            score += 0.42
            reasons.append("Không thấy vùng đầu trên mặt nước tại khu vực lòng hồ (nghi chìm/ngập mặt)")

        if has_shoulders and shoulder_tilt_deg >= 35:
            score += 0.20
            reasons.append(f"Trục vai nghiêng lệch mạnh ({shoulder_tilt_deg:.0f}°)")

        if visible_kpts_count <= 3 and trk.zone == "INNER_WATER" and aspect_w_over_h < 1.15:
            score += 0.22
            reasons.append("Phần lớn cơ thể chìm khuất dưới mặt nước")

        if foam_ratio > 0.22 and score >= 0.30:
            score += 0.15
            reasons.append(f"Mặt nước sủi bọt mạnh quanh thân trên ({foam_ratio*100:.0f}%)")

        if is_multi_frame and traj["is_stationary_in_water"]:
            score += 0.25
            reasons.append("Không có chuyển động tịnh tiến giữa lòng hồ")

        score = float(np.clip(score, 0.05, 0.96))
        if score >= 0.55:
            action_label = "Nguy cơ đuối nước"
        elif score >= 0.35:
            action_label = "Cần theo dõi sát"
        else:
            action_label = "Đang bơi / An toàn"
            if not reasons:
                reasons.append("Chưa ghi nhận dấu hiệu vùng vẫy hoặc chìm bất thường")

        return score, action_label, reasons

    def analyze_track(self, trk: TrackedSwimmer) -> dict:
        traj = trk.compute_trajectory_features()
        base_score, action_label, reasons = self._evaluate_posture_and_motion(trk, traj)

        # Ưu tiên sử dụng bộ phân loại 2 luồng học máy thật (Pose GBDT + Gated DINOv2-small RGB)
        if self.clf_bundle is not None:
            kp = trk.pose_buffer[-1] if len(trk.pose_buffer) > 0 else None
            rgb_crop = trk.rgb_buffer[-1] if len(trk.rgb_buffer) > 0 else None
            x_pose = extract_pose_feature_vector(kp, trk.bbox, rgb_crop)
            p_pose = float(self.clf_bundle["pose_model"].predict_proba(x_pose[None, :])[0, 1])

            should_run_rgb = (
                trk.last_rgb_prob is None
                or p_pose >= self.gate_threshold
                or base_score >= 0.35
                or (trk.hits - trk.last_rgb_eval_hit) >= 5
            )

            rgb_triggered = False
            if should_run_rgb and rgb_crop is not None and self.dinov2_encoder is not None:
                emb = self.dinov2_encoder.encode([rgb_crop], batch_size=1)
                p_rgb = float(self.clf_bundle["rgb_model"].predict_proba(emb)[0, 1])
                trk.last_rgb_prob = p_rgb
                trk.last_rgb_eval_hit = trk.hits
                rgb_triggered = True
            else:
                p_rgb = float(trk.last_rgb_prob) if trk.last_rgb_prob is not None else p_pose

            w_rgb = float(self.clf_bundle.get("w_rgb", 0.60))
            w_pose = float(self.clf_bundle.get("w_pose", 1.0 - w_rgb))
            tau = float(self.clf_bundle.get("tau", 0.55))

            if self.dinov2_encoder is None and trk.last_rgb_prob is None:
                p_ml = p_pose
            else:
                p_ml = float(np.clip(w_rgb * p_rgb + w_pose * p_pose, 0.0, 1.0))

            # Làm mượt xác suất theo cửa sổ thời gian 4.0s khi xử lý luồng Video/Camera
            if len(trk.history) >= 2:
                now_ts = trk.last_seen_ts
                trk.ml_prob_history.append((now_ts, p_ml))
                rec = [v for (t, v) in trk.ml_prob_history if (now_ts - t) <= 4.0]
                if len(rec) >= 3:
                    p_smooth = float(np.mean(rec))
                    hits_hi = sum(1 for v in rec if v >= 0.85 * tau)
                    if p_smooth >= tau and hits_hi < 2:
                        p_smooth = min(p_smooth, 0.92 * tau)
                else:
                    p_smooth = p_ml

                # Bơi tịnh tiến rất rõ -> giảm nhẹ điểm để hạn chế báo động giả khi bơi sải/bơi ếch mạnh
                if len(trk.history) >= 5 and traj["net_displacement_ratio"] >= 0.65:
                    p_smooth *= 0.80
            else:
                p_smooth = p_ml

            risk_score = round(float(np.clip(_calibrate_to_ui_risk(p_smooth, tau), 0.0, 1.0)), 3)
            if risk_score >= 0.55:
                action_label = "Nguy cơ đuối nước"
            elif risk_score >= 0.35:
                action_label = "Cần theo dõi sát"
            else:
                action_label = "Đang bơi / An toàn"

            ml_line = (
                f"AI 2 luồng DINOv2+Pose: {p_smooth * 100:.0f}% "
                f"| RGB: {p_rgb * 100:.0f}% | Pose: {p_pose * 100:.0f}%"
            )
            combined_reasons = [ml_line] + [r for r in reasons[:2]]

            return {
                "risk_score": risk_score,
                "action_label": action_label,
                "rgb_gated_on": rgb_triggered,
                "trajectory": traj,
                "reasons": combined_reasons,
                "ml_active": True,
                "p_rgb": round(p_rgb, 3),
                "p_pose": round(p_pose, 3),
                "p_ml": round(p_smooth, 3),
            }

        # Fallback: PoseC3D / r3d_18 / Heuristic thuần khi chưa có weights/behavior_classifier.joblib
        # [Luồng 1] PoseC3D 3D-CNN (khi đã có chuỗi >= 6 frames & trọng số)
        pose_prob = base_score
        if self.pose_net is not None and len(trk.pose_buffer) >= 6:
            vol = build_pose_heatmap_volume(list(trk.pose_buffer), trk.bbox).unsqueeze(0).to(self.device)
            with torch.no_grad():
                logits = self.pose_net(vol)
                p_drown = float(torch.softmax(logits, dim=1)[0, 1].item())
            pose_prob = 0.60 * p_drown + 0.40 * base_score
            if p_drown > 0.55:
                reasons.insert(0, f"PoseC3D phát hiện chuỗi vùng vẫy ({p_drown * 100:.0f}%)")

        # [Luồng 2] Gated RGB Video Stream (kích hoạt khi pose_prob >= gate_threshold)
        rgb_triggered = pose_prob >= self.gate_threshold
        final_prob = pose_prob

        if rgb_triggered and self.rgb_net is not None and len(trk.rgb_buffer) >= 8:
            idxs = np.linspace(0, len(trk.rgb_buffer) - 1, 16).astype(int)
            frames = np.stack([trk.rgb_buffer[i] for i in idxs], axis=0)
            clip = torch.from_numpy(frames).permute(3, 0, 1, 2).float().unsqueeze(0).to(self.device) / 255.0
            mean = torch.tensor([0.432, 0.394, 0.376], device=self.device).view(1, 3, 1, 1, 1)
            std = torch.tensor([0.228, 0.221, 0.217], device=self.device).view(1, 3, 1, 1, 1)
            clip = (clip - mean) / std

            with torch.no_grad():
                rgb_logits = self.rgb_net(clip)
                rgb_prob = float(torch.softmax(rgb_logits, dim=1)[0, 1].item())
            final_prob = 0.50 * pose_prob + 0.50 * rgb_prob
            reasons.append(f"Gated RGB Video xác nhận ({rgb_prob * 100:.0f}%)")

        final_prob = round(float(np.clip(final_prob, 0.0, 1.0)), 3)
        if final_prob >= 0.55:
            action_label = "Nguy cơ đuối nước"
        elif final_prob >= 0.35:
            action_label = "Cần theo dõi sát"

        return {
            "risk_score": final_prob,
            "action_label": action_label,
            "rgb_gated_on": rgb_triggered,
            "trajectory": traj,
            "reasons": reasons,
            "ml_active": False,
            "p_rgb": None,
            "p_pose": None,
            "p_ml": None,
        }
