"""
Module trích xuất đặc trưng dùng chung cho luồng huấn luyện & suy luận hành vi (Stage 3-4):
  - Luồng Pose + Hình học + Bọt sóng: vector 62 chiều (`POSE_FEAT_DIM = 62`).
  - Luồng RGB: backbone `facebook/dinov2-small` cho vector embedding 384 chiều.
Đảm bảo nhất quán 100% giữa lúc huấn luyện offline và suy luận thời gian thực.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

POSE_FEAT_DIM = 62

# Chỉ số 17 keypoints theo chuẩn COCO
NOSE = 0
L_EYE, R_EYE, L_EAR, R_EAR = 1, 2, 3, 4
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12


def crop_person_rgb(
    frame_bgr: np.ndarray,
    bbox_xyxy: list[float] | tuple[float, float, float, float] | np.ndarray,
    pad: float = 0.15,
    size: int = 224,
) -> np.ndarray:
    """
    Cắt vùng người từ `frame_bgr` có nới rộng biên `pad`, kẹp trong khung hình,
    chuyển BGR -> RGB và resize về `(size, size)`.
    """
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy[:4]]
    bw = max(x2 - x1, 2.0)
    bh = max(y2 - y1, 2.0)

    px = pad * bw
    py = pad * bh
    cx1 = max(0, int(np.floor(x1 - px)))
    cy1 = max(0, int(np.floor(y1 - py)))
    cx2 = min(w, int(np.ceil(x2 + px)))
    cy2 = min(h, int(np.ceil(y2 + py)))

    if cx2 <= cx1 or cy2 <= cy1:
        return np.zeros((size, size, 3), dtype=np.uint8)

    crop_bgr = frame_bgr[cy1:cy2, cx1:cx2]
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    return cv2.resize(crop_rgb, (size, size), interpolation=cv2.INTER_LINEAR)


def estimate_foam_turbulence(rgb_crop: np.ndarray | None) -> float:
    """Đo tỷ lệ bọt sóng trắng xóa ở 65% phần trên crop RGB (S < 42, V > 210 trong HSV)."""
    if rgb_crop is None or rgb_crop.size == 0:
        return 0.0
    upper_h = max(1, int(rgb_crop.shape[0] * 0.65))
    upper = rgb_crop[:upper_h, :]
    hsv = cv2.cvtColor(upper, cv2.COLOR_RGB2HSV)
    foam_mask = (hsv[:, :, 1] < 42) & (hsv[:, :, 2] > 210)
    return float(np.mean(foam_mask))


def extract_pose_feature_vector(
    kp_xyc: np.ndarray | None,
    bbox_xyxy: list[float] | tuple[float, float, float, float] | np.ndarray,
    rgb_crop: np.ndarray | None = None,
) -> np.ndarray:
    """
    Trích xuất vector đặc trưng 62 chiều từ 17 keypoints (tọa độ ảnh gốc) + bbox + mật độ bọt sóng.
      [0:51]  : 17 * (nx, ny, conf) chuẩn hóa theo bbox
      [51]    : tỷ lệ khớp thấy rõ (conf >= 0.25)
      [52]    : trung bình conf 17 khớp
      [53]    : góc nghiêng trục thân (độ, 0 = thẳng đứng)
      [54]    : cờ trục thân hợp lệ (1.0 / 0.0)
      [55]    : hiệu tung độ chuẩn hóa (sh_y - nose_y) / bh (>0: đầu cao hơn vai)
      [56]    : cờ thấy vùng đầu (max(kp[:5, 2]) >= 0.22)
      [57]    : (sh_y - lwrist_y) / bh (>0: cổ tay trái cao hơn vai)
      [58]    : (sh_y - rwrist_y) / bh (>0: cổ tay phải cao hơn vai)
      [59]    : sải tay chuẩn hóa |lwrist_x - rwrist_x| / bw
      [60]    : tỷ lệ khung hình bh / bw
      [61]    : tỷ lệ bọt sóng phần trên
    """
    feat = np.zeros(POSE_FEAT_DIM, dtype=np.float32)

    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy[:4]]
    bw = max(x2 - x1, 1.0)
    bh = max(y2 - y1, 1.0)
    feat[60] = float(bh / bw)
    feat[61] = estimate_foam_turbulence(rgb_crop) if rgb_crop is not None else 0.0

    if kp_xyc is None:
        return feat

    kp = np.asarray(kp_xyc, dtype=np.float32)
    if kp.ndim != 2 or kp.shape[0] < 17 or kp.shape[1] < 3 or float(np.max(kp[:, 2])) < 0.05:
        return feat

    kp = kp[:17, :3]
    nx = np.clip((kp[:, 0] - x1) / bw, -0.5, 1.5)
    ny = np.clip((kp[:, 1] - y1) / bh, -0.5, 1.5)
    conf = np.clip(kp[:, 2], 0.0, 1.0)

    feat[0:51:3] = nx
    feat[1:51:3] = ny
    feat[2:51:3] = conf

    vis25 = conf >= 0.25
    feat[51] = float(np.mean(vis25))
    feat[52] = float(np.mean(conf))

    has_sh = bool(conf[L_SHOULDER] >= 0.25 and conf[R_SHOULDER] >= 0.25)
    has_hp = bool(conf[L_HIP] >= 0.25 and conf[R_HIP] >= 0.25)

    if has_sh:
        sh_x = 0.5 * float(kp[L_SHOULDER, 0] + kp[R_SHOULDER, 0])
        sh_y = 0.5 * float(kp[L_SHOULDER, 1] + kp[R_SHOULDER, 1])

        if has_hp:
            hp_x = 0.5 * float(kp[L_HIP, 0] + kp[R_HIP, 0])
            hp_y = 0.5 * float(kp[L_HIP, 1] + kp[R_HIP, 1])
            dx = abs(sh_x - hp_x)
            dy = hp_y - sh_y
            if abs(dy) < 1e-6:
                dy = 1e-6
            feat[53] = float(np.degrees(np.arctan2(dx, dy)))
            feat[54] = 1.0

        if conf[NOSE] >= 0.22:
            feat[55] = float((sh_y - float(kp[NOSE, 1])) / bh)

        if conf[L_WRIST] >= 0.20:
            feat[57] = float((sh_y - float(kp[L_WRIST, 1])) / bh)
        if conf[R_WRIST] >= 0.20:
            feat[58] = float((sh_y - float(kp[R_WRIST, 1])) / bh)

    feat[56] = 1.0 if float(np.max(conf[:5])) >= 0.22 else 0.0

    if conf[L_WRIST] >= 0.20 and conf[R_WRIST] >= 0.20:
        feat[59] = float(abs(float(kp[L_WRIST, 0]) - float(kp[R_WRIST, 0])) / bw)

    return feat


class DINOv2CropEncoder:
    """Bộ trích đặc trưng hình ảnh 384 chiều từ `facebook/dinov2-small` cho crop người 224x224."""

    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, model_name: str = "facebook/dinov2-small", device: str | None = None, size: int = 224):
        from transformers import AutoModel

        self.model_name = model_name
        self.size = size
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()

    @torch.no_grad()
    def encode(self, rgb_crops: list[np.ndarray], batch_size: int = 32) -> np.ndarray:
        if not rgb_crops:
            return np.zeros((0, 384), dtype=np.float32)

        embs: list[np.ndarray] = []
        for start in range(0, len(rgb_crops), batch_size):
            batch = rgb_crops[start : start + batch_size]
            prep = []
            for crop in batch:
                if crop.shape[0] != self.size or crop.shape[1] != self.size:
                    img = cv2.resize(crop, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
                else:
                    img = crop
                norm_img = (img.astype(np.float32) / 255.0 - self.MEAN) / self.STD
                prep.append(norm_img)

            arr = np.stack(prep, axis=0).transpose(0, 3, 1, 2)
            tensor = torch.from_numpy(arr).to(self.device)
            out = self.model(pixel_values=tensor).pooler_output
            embs.append(out.detach().cpu().numpy().astype(np.float32))

        return np.concatenate(embs, axis=0)
