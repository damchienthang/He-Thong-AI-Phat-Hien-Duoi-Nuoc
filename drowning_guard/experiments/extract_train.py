"""Trich dac trung RGB + khung xuong cho moi khung nguoi da gan nhan (ground truth)."""
import json, sys, time
import numpy as np
import torch
from PIL import Image
sys.path.insert(0, "/home/claude/drowning_guard")
from dg.features import crop_person, RGBEncoder, PoseEncoder

torch.set_num_threads(2)
meta = json.load(open("/home/claude/dd/meta.json"))
rgb, pose = RGBEncoder(), PoseEncoder()
X_rgb, X_pose, y, img_name, box_px = [], [], [], [], []
t0 = time.time()
for k, m in enumerate(meta):
    im = Image.open(f"/home/claude/dd/images/{m['name']}.jpg").convert("RGB")
    W, H = im.size
    crops, whs = [], []
    for c, cx, cy, bw, bh in m["labels"]:
        box = ((cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H)
        crops.append(crop_person(im, box)); whs.append((bw * W, bh * H))
        y.append(c); img_name.append(m["name"]); box_px.append(box)
    X_rgb.append(rgb(crops)); X_pose.append(pose(crops, whs))
    if k % 200 == 0:
        print(k, len(meta), round(time.time() - t0), "s", flush=True)
np.savez_compressed("/home/claude/dd/train_feats.npz", X_rgb=np.concatenate(X_rgb), X_pose=np.concatenate(X_pose),
                    y=np.array(y), img=np.array(img_name), box=np.array(box_px))
print("done", len(y), round(time.time() - t0), "s")
