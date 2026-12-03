"""Hai luong dac trung cho tung nguoi: hinh anh (RGB, DINOv2-small) va khung xuong (YOLO26-pose)."""
import numpy as np
import torch
from PIL import Image

POSE_DIM = 17 * 3 + 9  # 51 diem + 9 dac trung suy ra


def crop_person(img: Image.Image, box, pad=0.15):
    """Cat vung nguoi tu anh PIL, mo rong khung pad moi phia."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    x1 = max(0, x1 - pad * w); y1 = max(0, y1 - pad * h)
    x2 = min(img.width, x2 + pad * w); y2 = min(img.height, y2 + pad * h)
    return img.crop((int(x1), int(y1), int(max(x2, x1 + 2)), int(max(y2, y1 + 2))))


class RGBEncoder:
    """Vector 384 chieu tu DINOv2-small (cung ho backbone voi RF-DETR)."""

    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, size=224):
        from transformers import AutoModel
        self.model = AutoModel.from_pretrained("facebook/dinov2-small").eval()
        self.size = size

    @torch.no_grad()
    def __call__(self, crops):
        if not crops:
            return np.zeros((0, 384), np.float32)
        arr = np.stack([(np.asarray(c.convert("RGB").resize((self.size, self.size), Image.BILINEAR), np.float32) / 255.0 - self.MEAN) / self.STD
                        for c in crops]).transpose(0, 3, 1, 2)
        out = self.model(pixel_values=torch.from_numpy(arr)).pooler_output
        return out.numpy().astype(np.float32)


# chi so diem COCO
NOSE, LSH, RSH, LEL, REL, LWR, RWR, LHIP, RHIP = 0, 5, 6, 7, 8, 9, 10, 11, 12


def pose_features(kp, box_wh):
    """kp: (17,3) toa do x,y chuan hoa theo vung cat [0,1] + do tin cay; box_wh: (w,h) cua khung nguoi."""
    f = np.zeros(POSE_DIM, np.float32)
    if kp is None:
        f[-1] = 0.0  # khong tim thay khung xuong
        f[-2] = box_wh[1] / max(box_wh[0], 1)
        return f
    f[:51] = kp.reshape(-1)
    vis = kp[:, 2] >= 0.5
    f[51] = vis.mean()
    def mid(a, b):
        return (kp[a, :2] + kp[b, :2]) / 2 if vis[a] and vis[b] else None
    sh, hp = mid(LSH, RSH), mid(LHIP, RHIP)
    if sh is not None and hp is not None:
        v = sh - hp
        f[52] = np.degrees(np.arctan2(abs(v[0]), -v[1] + 1e-6))  # 0 = than thang dung
        f[53] = 1.0
    if sh is not None and vis[NOSE]:
        f[54] = sh[1] - kp[NOSE, 1]  # >0: dau cao hon vai
    if sh is not None:
        f[55] = sh[1] - kp[LWR, 1] if vis[LWR] else 0.0  # >0: co tay tren vai
        f[56] = sh[1] - kp[RWR, 1] if vis[RWR] else 0.0
        f[57] = (abs(kp[LWR, 0] - kp[RWR, 0])) if vis[LWR] and vis[RWR] else 0.0  # do dang tay
    f[58] = box_wh[1] / max(box_wh[0], 1)  # ti le cao/rong khung
    f[59] = 1.0  # co khung xuong
    return f


class PoseEncoder:
    """Uoc luong 17 diem khung xuong tren vung cat (top-down), dung YOLO26s-pose."""

    def __init__(self, weights="yolo26s-pose.pt", imgsz=320):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.imgsz = imgsz

    def __call__(self, crops, boxes_wh):
        feats = []
        for c, wh in zip(crops, boxes_wh):
            r = self.model.predict(c, verbose=False, conf=0.25, imgsz=self.imgsz)[0]
            kp = None
            if r.keypoints is not None and len(r.boxes) > 0 and r.keypoints.conf is not None:
                i = int(r.boxes.conf.argmax())
                xy = r.keypoints.xy[i].numpy() / np.array([c.width, c.height])
                kp = np.concatenate([xy, r.keypoints.conf[i].numpy()[:, None]], 1)
            feats.append(pose_features(kp, wh))
        return np.stack(feats) if feats else np.zeros((0, POSE_DIM), np.float32)
