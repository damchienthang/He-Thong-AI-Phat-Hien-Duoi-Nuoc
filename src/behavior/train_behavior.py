"""
Huấn luyện bộ phân loại hành vi 2 luồng (Pose GBDT + DINOv2-small RGB) không rò rỉ dữ liệu:
  - Dữ liệu chính: `datasets/pool_v1/{train,valid,test}` đã khử trùng lặp `.rf.*` và gom nhóm theo video/chuỗi ảnh.
  - Chia Train/Test chặt chẽ bằng `GroupShuffleSplit` (`train_groups ∩ test_groups == ∅`).
  - Khai thác Hard Negatives (mẫu bơi thật khó) từ 4 video bơi bình thường (chỉ đưa vào tập Train).
  - 4 video bơi bình thường còn lại + `Drowning PSA` được giữ hoàn toàn ngoài tập huấn luyện để đánh giá thực tế.
  - Lưu cache đặc trưng tại `datasets/behavior_feats.npz`, báo cáo tại `results/behavior_eval.json`,
    và trọng số sản phẩm tại `weights/behavior_classifier.joblib`.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import re
import sys
import time
import unicodedata

import cv2
import joblib
import numpy as np
from PIL import Image
from scipy.stats import binomtest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.behavior.features import DINOv2CropEncoder, crop_person_rgb, extract_pose_feature_vector
from src.roi.pool_roi import PoolROIManager

POOL_V1_ROOT = PROJECT_ROOT / "datasets" / "pool_v1"
VIDEO_DIR = PROJECT_ROOT / "datasets" / "new_dataset" / "video"
POSE_WEIGHTS = PROJECT_ROOT / "weights" / "yolov8n-pose.pt"
POOL_V1_CACHE_PATH = PROJECT_ROOT / "datasets" / "pool_v1_feats_cache.npz"
CACHE_NPZ_PATH = PROJECT_ROOT / "datasets" / "behavior_feats.npz"
EVAL_JSON_PATH = PROJECT_ROOT / "results" / "behavior_eval.json"
PRODUCT_JOBLIB_PATH = PROJECT_ROOT / "weights" / "behavior_classifier.joblib"

SEED = 42


def norm_ascii(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower()


def extract_video_group(base_name: str) -> str:
    """
    Gom các ảnh thuộc cùng 1 video gốc hoặc cùng block chuỗi ảnh liên tiếp về chung 1 group ID
    để ngăn tuyệt đối rò rỉ khung hình kề nhau giữa Train và Test.
    """
    s = base_name
    for _ in range(3):
        s = re.sub(r"_(jpg|jpeg|png|bmp|webp)$", "", s, flags=re.IGNORECASE)

    # Dạng trích xuất từ video: <ten_video>_mp4-0123 hoặc _MP4-18
    m_vid = re.match(r"^(.*?)_(?:mp4|mov|avi|mkv|webm)[_-]\d+$", s, flags=re.IGNORECASE)
    if m_vid:
        return f"vid:{m_vid.group(1)}"

    # Dạng KakaoTalk_YYYYMMDD_HHMMSS_NN
    m_kakao = re.match(r"^(KakaoTalk_\d+_\d+)_\d+$", s, flags=re.IGNORECASE)
    if m_kakao:
        return f"vid:{m_kakao.group(1)}"

    # Dạng chuỗi đánh số: image1990, 007053, output_0384, dr96 -> gom khối 100 khung liên tiếp
    m_seq = re.match(r"^(.*?)[_-]?(\d+)$", s)
    if m_seq:
        prefix = m_seq.group(1)
        num = int(m_seq.group(2))
        return f"seq:{prefix}:{num // 100}"

    return f"other:{s}"


def collect_deduplicated_pool_v1(root: Path) -> list[dict]:
    """Quét train/valid/test trong pool_v1, bỏ bản trùng `.rf.*`, giữ class 1 (drowning) và 2 (swimming)."""
    unique_items: dict[str, dict] = {}
    img_exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

    for sp in ("train", "valid", "test"):
        lbl_dir = root / sp / "labels"
        img_dir = root / sp / "images"
        if not lbl_dir.exists() or not img_dir.exists():
            continue

        # Map base -> image path trong split hiện tại
        img_map: dict[str, Path] = {}
        with os.scandir(img_dir) as it:
            for entry in it:
                if entry.is_file() and entry.name.lower().endswith(img_exts):
                    b = entry.name.split(".rf.")[0]
                    if b not in img_map:
                        img_map[b] = Path(entry.path)

        with os.scandir(lbl_dir) as it:
            for entry in it:
                if not entry.is_file() or not entry.name.endswith(".txt"):
                    continue
                base = entry.name.split(".rf.")[0]
                if base in unique_items or base not in img_map:
                    continue

                boxes = []
                with open(entry.path, "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) < 5:
                            continue
                        cls_id = int(parts[0])
                        if cls_id not in (1, 2):
                            continue
                        label = 1 if cls_id == 1 else 0  # 1=drowning, 0=swimming
                        cx, cy, bw, bh = [float(x) for x in parts[1:5]]
                        boxes.append((label, cx, cy, bw, bh))

                if boxes:
                    unique_items[base] = {
                        "base": base,
                        "group": extract_video_group(base),
                        "img_path": img_map[base],
                        "boxes": boxes,
                    }

    items = sorted(unique_items.values(), key=lambda x: x["base"])
    return items


def stratified_round_robin_cap(records: list[dict], target_per_class: int, seed: int = SEED) -> list[dict]:
    """Lấy mẫu cân bằng theo từng `video_group` để đa dạng tối đa bối cảnh và không bị 1 video lớn át nhóm."""
    rng = random.Random(seed)
    selected: list[dict] = []

    for cls_val in (0, 1):
        by_group: dict[str, list[dict]] = defaultdict(list)
        for rec in records:
            if rec["y"] == cls_val:
                by_group[rec["group"]].append(rec)

        groups = sorted(by_group.keys())
        rng.shuffle(groups)
        for g in groups:
            rng.shuffle(by_group[g])

        cls_picked: list[dict] = []
        idx = 0
        while len(cls_picked) < target_per_class:
            added_this_round = False
            for g in groups:
                lst = by_group[g]
                if idx < len(lst):
                    cls_picked.append(lst[idx])
                    added_this_round = True
                    if len(cls_picked) >= target_per_class:
                        break
            if not added_this_round:
                break
            idx += 1

        selected.extend(cls_picked)

    return selected


def find_hard_negative_videos(video_dir: Path) -> list[Path]:
    """Chọn đúng 4 video bơi thật để khai thác hard negatives đưa vào tập Train (giữ nguyên 4 video Eval)."""
    if not video_dir.exists():
        return []

    all_mp4s = sorted(
        [Path(e.path) for e in os.scandir(video_dir) if e.is_file() and e.name.lower().endswith(".mp4")],
        key=lambda p: p.name,
    )
    matchers = [
        lambda n: ("boi cho" in n and ("p1" in n or "kieu nay" in n)),
        lambda n: ("boi ech" in n or "breaststroke" in n),
        lambda n: ("funny swimming" in n),
        lambda n: ("ngup sinh ton" in n),
    ]
    chosen: list[Path] = []
    for fn in matchers:
        for p in all_mp4s:
            if p not in chosen and fn(norm_ascii(p.name)):
                chosen.append(p)
                break
    return chosen


def extract_pose_crop_and_offset(frame_bgr: np.ndarray, bbox: list[float]) -> tuple[np.ndarray | None, tuple[float, float]]:
    """Cắt crop có đệm 20% phục vụ batch YOLOv8n-pose giống `PoolPersonDetector.enrich_pose_for_water_dets`."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    pad_x, pad_y = int(0.20 * bw), int(0.20 * bh)
    cx1, cy1 = max(0, int(x1) - pad_x), max(0, int(y1) - pad_y)
    cx2, cy2 = min(w, int(x2) + pad_x), min(h, int(y2) + pad_y)
    if cx2 - cx1 < 12 or cy2 - cy1 < 12:
        return None, (0.0, 0.0)
    return frame_bgr[cy1:cy2, cx1:cx2], (float(cx1), float(cy1))


def run_pose_batch(
    pose_model: YOLO,
    pose_crops: list[np.ndarray | None],
    pose_offsets: list[tuple[float, float]],
    batch_size: int = 32,
) -> list[np.ndarray | None]:
    """Chạy YOLO-pose theo lô để tăng tốc độ CPU mà vẫn ra tọa độ ảnh gốc chính xác."""
    kps_out: list[np.ndarray | None] = [None] * len(pose_crops)
    valid_idxs = [i for i, c in enumerate(pose_crops) if c is not None]
    for start in range(0, len(valid_idxs), batch_size):
        chunk_idxs = valid_idxs[start : start + batch_size]
        chunk_imgs = [pose_crops[i] for i in chunk_idxs]
        results = pose_model.predict(chunk_imgs, conf=0.08, imgsz=256, verbose=False)
        for idx_orig, r in zip(chunk_idxs, results):
            if r.keypoints is not None and len(r.keypoints) > 0:
                kd = r.keypoints.data[0].cpu().numpy().copy()
                ox, oy = pose_offsets[idx_orig]
                kd[:, 0] += ox
                kd[:, 1] += oy
                kps_out[idx_orig] = kd.astype(np.float32)
    return kps_out


def build_and_extract_features() -> dict[str, np.ndarray]:
    print("[2/5] Khởi tạo YOLOv8n-pose + DINOv2-small...", flush=True)
    pose_model = YOLO(str(POSE_WEIGHTS) if POSE_WEIGHTS.exists() else "yolov8n-pose.pt")
    rgb_encoder = DINOv2CropEncoder()

    X_rgb_list: list[np.ndarray] = []
    X_pose_list: list[np.ndarray] = []
    y_list: list[int] = []
    split_list: list[str] = []
    group_list: list[str] = []
    hardneg_list: list[bool] = []

    if POOL_V1_CACHE_PATH.exists():
        print(f"[Cache] Đã tìm thấy cache pool_v1 tại {POOL_V1_CACHE_PATH}, bỏ qua [1/5]-[3/5]!", flush=True)
        npz_p1 = np.load(POOL_V1_CACHE_PATH, allow_pickle=False)
        X_rgb_list.append(npz_p1["X_rgb"])
        X_pose_list.append(npz_p1["X_pose"])
        y_list.extend(npz_p1["y"].tolist())
        split_list.extend(npz_p1["split"].tolist())
        group_list.extend(npz_p1["groups"].tolist())
        hardneg_list.extend(npz_p1["is_hardneg"].tolist())
    else:
        print("[1/5] Quét dữ liệu pool_v1 và khử trùng lặp .rf.* ...", flush=True)
        items = collect_deduplicated_pool_v1(POOL_V1_ROOT)
        print(f"      Tổng ảnh duy nhất có nhãn bơi/đuối nước: {len(items)}", flush=True)

        all_records: list[dict] = []
        for it in items:
            try:
                with Image.open(it["img_path"]) as im_hdr:
                    W, H = im_hdr.size
            except Exception:
                continue
            for label, cx, cy, bw, bh in it["boxes"]:
                bw_px = bw * W
                bh_px = bh * H
                if bw_px < 18 or bh_px < 18:
                    continue
                x1 = max(0.0, (cx - bw / 2.0) * W)
                y1 = max(0.0, (cy - bh / 2.0) * H)
                x2 = min(float(W), (cx + bw / 2.0) * W)
                y2 = min(float(H), (cy + bh / 2.0) * H)
                if x2 - x1 < 18 or y2 - y1 < 18:
                    continue
                all_records.append({
                    "y": label,
                    "group": it["group"],
                    "base": it["base"],
                    "img_path": str(it["img_path"]),
                    "bbox": [x1, y1, x2, y2],
                })

        y_all = np.array([r["y"] for r in all_records])
        g_all = np.array([r["group"] for r in all_records])
        print(f"      Tổng box hợp lệ (>=18px): {len(all_records)} (swimming={(y_all==0).sum()}, drowning={(y_all==1).sum()}, số nhóm={len(set(g_all))})", flush=True)

        gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
        tr_idx, te_idx = next(gss.split(all_records, y_all, g_all))
        train_raw = [all_records[i] for i in tr_idx]
        test_raw = [all_records[i] for i in te_idx]

        tr_groups = {r["group"] for r in train_raw}
        te_groups = {r["group"] for r in test_raw}
        assert len(tr_groups & te_groups) == 0, "Rò rỉ nhóm giữa Train và Test!"
        print(f"      Chia GroupShuffleSplit: train_raw={len(train_raw)} ({len(tr_groups)} nhóm), test_raw={len(test_raw)} ({len(te_groups)} nhóm), giao=0", flush=True)

        train_recs = stratified_round_robin_cap(train_raw, target_per_class=550, seed=SEED)
        test_recs = stratified_round_robin_cap(test_raw, target_per_class=250, seed=SEED)
        print(f"      Sau lấy mẫu cân bằng theo nhóm: train={len(train_recs)}, test={len(test_recs)}", flush=True)

        def process_pool_subset(recs: list[dict], split_name: str):
            by_img: dict[str, list[dict]] = defaultdict(list)
            for r in recs:
                by_img[r["img_path"]].append(r)

            rgb_crops_buf: list[np.ndarray] = []
            pose_crops_buf: list[np.ndarray | None] = []
            pose_offsets_buf: list[tuple[float, float]] = []
            bboxes_buf: list[list[float]] = []
            meta_buf: list[tuple[int, str]] = []
            crops_done = 0

            def flush_chunk():
                nonlocal crops_done
                if not rgb_crops_buf:
                    return
                kps = run_pose_batch(pose_model, pose_crops_buf, pose_offsets_buf, batch_size=32)
                pvecs = [
                    extract_pose_feature_vector(kp, bbox, rgb_c)
                    for kp, bbox, rgb_c in zip(kps, bboxes_buf, rgb_crops_buf)
                ]
                embs = rgb_encoder.encode(rgb_crops_buf, batch_size=32)
                X_rgb_list.append(embs)
                X_pose_list.append(np.stack(pvecs, axis=0))
                for yv, gv in meta_buf:
                    y_list.append(yv)
                    split_list.append(split_name)
                    group_list.append(gv)
                    hardneg_list.append(False)
                crops_done += len(rgb_crops_buf)
                rgb_crops_buf.clear()
                pose_crops_buf.clear()
                pose_offsets_buf.clear()
                bboxes_buf.clear()
                meta_buf.clear()

            t0 = time.time()
            img_paths = list(by_img.keys())
            for idx_im, im_path in enumerate(img_paths):
                frame = cv2.imread(im_path)
                if frame is None:
                    continue
                for r in by_img[im_path]:
                    crop_rgb = crop_person_rgb(frame, r["bbox"], pad=0.15, size=224)
                    p_crop, p_off = extract_pose_crop_and_offset(frame, r["bbox"])
                    rgb_crops_buf.append(crop_rgb)
                    pose_crops_buf.append(p_crop)
                    pose_offsets_buf.append(p_off)
                    bboxes_buf.append(r["bbox"])
                    meta_buf.append((r["y"], r["group"]))

                if len(rgb_crops_buf) >= 64 or (idx_im + 1) == len(img_paths):
                    flush_chunk()

                if (idx_im + 1) % 100 == 0 or (idx_im + 1) == len(img_paths):
                    elapsed = max(time.time() - t0, 1e-3)
                    print(
                        f"      [{split_name}] {idx_im + 1}/{len(img_paths)} ảnh | "
                        f"{crops_done} crops ({crops_done / elapsed:.1f} crops/s, {elapsed:.1f}s)",
                        flush=True,
                    )

        print("[3/5] Trích đặc trưng pool_v1 (Train & Test)...", flush=True)
        process_pool_subset(train_recs, "train")
        process_pool_subset(test_recs, "test")

        POOL_V1_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            POOL_V1_CACHE_PATH,
            X_rgb=np.concatenate(X_rgb_list, axis=0).astype(np.float32),
            X_pose=np.concatenate(X_pose_list, axis=0).astype(np.float32),
            y=np.array(y_list, dtype=np.int64),
            split=np.array(split_list),
            groups=np.array(group_list),
            is_hardneg=np.array(hardneg_list, dtype=bool),
        )
        print(f"      [Cache] Đã lưu checkpoint pool_v1 tại: {POOL_V1_CACHE_PATH} ({len(y_list)} mẫu)", flush=True)

    # Khai thác Hard Negatives từ 4 video bơi bình thường dùng YOLOv8n-pose + PoolROIManager (nhanh ~20x)
    print("[4/5] Khai thác Hard Negatives từ 4 video bơi thật (chỉ đưa vào Train)...", flush=True)
    hn_videos = find_hard_negative_videos(VIDEO_DIR)
    print(f"      Đã chọn {len(hn_videos)} video Hard-Negative:", flush=True)
    for vp in hn_videos:
        print(f"        - {vp.name}", flush=True)

    if hn_videos:
        roi = PoolROIManager(polygon=None, auto_water_fallback=True)

        for v_idx, vp in enumerate(hn_videos):
            hn_cache_path = PROJECT_ROOT / "datasets" / f"hardneg_v{v_idx}_cache.npz"
            if hn_cache_path.exists():
                npz_hn = np.load(hn_cache_path, allow_pickle=False)
                n_hn = len(npz_hn["y"])
                if n_hn > 0:
                    X_rgb_list.append(npz_hn["X_rgb"])
                    X_pose_list.append(npz_hn["X_pose"])
                    y_list.extend(npz_hn["y"].tolist())
                    split_list.extend(npz_hn["split"].tolist())
                    group_list.extend(npz_hn["groups"].tolist())
                    hardneg_list.extend(npz_hn["is_hardneg"].tolist())
                print(f"        [Cache] Đã nạp {n_hn} crop bơi thật từ {hn_cache_path.name} ({vp.name})", flush=True)
                continue

            cap = cv2.VideoCapture(str(vp))
            if not cap.isOpened():
                print(f"      [Cảnh báo] Không mở được video: {vp}", flush=True)
                continue
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
            if total_frames < 20:
                cap.release()
                continue

            sample_indices = np.linspace(int(total_frames * 0.05), int(total_frames * 0.95), 50, dtype=int)
            raw_items: list[tuple[np.ndarray, np.ndarray | None, tuple[float, float], list[float]]] = []
            t_vid = time.time()

            for idx_s, f_idx in enumerate(sample_indices):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_idx))
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                fh, fw = frame.shape[:2]
                if max(fh, fw) > 960:
                    scale = 960.0 / float(max(fh, fw))
                    frame = cv2.resize(frame, (int(round(fw * scale)), int(round(fh * scale))), interpolation=cv2.INTER_AREA)

                roi.update_frame(frame)
                preds = pose_model.predict(frame, conf=0.35, imgsz=640, classes=[0], verbose=False)
                dets: list[dict] = []
                if preds and preds[0].boxes is not None:
                    for b in preds[0].boxes:
                        xyxy = b.xyxy[0].cpu().numpy().tolist()
                        dets.append({"bbox": [float(v) for v in xyxy], "conf": float(b.conf[0].cpu().numpy())})

                water_dets, _ = roi.filter_water_detections(dets)
                for d in water_dets:
                    bx1, by1, bx2, by2 = d["bbox"]
                    if (bx2 - bx1) < 24 or (by2 - by1) < 24:
                        continue
                    crop_rgb = crop_person_rgb(frame, d["bbox"], pad=0.15, size=224)
                    p_crop, p_off = extract_pose_crop_and_offset(frame, d["bbox"])
                    raw_items.append((crop_rgb, p_crop, p_off, d["bbox"]))

                if (idx_s + 1) % 25 == 0:
                    print(f"        ... {vp.name}: {idx_s + 1}/50 frames ({len(raw_items)} crops, {time.time() - t_vid:.1f}s)", flush=True)

            cap.release()
            if len(raw_items) > 60:
                pick = np.linspace(0, len(raw_items) - 1, 60, dtype=int)
                raw_items = [raw_items[i] for i in pick]

            if raw_items:
                rgb_c_list = [x[0] for x in raw_items]
                p_c_list = [x[1] for x in raw_items]
                p_off_list = [x[2] for x in raw_items]
                b_list = [x[3] for x in raw_items]

                kps = run_pose_batch(pose_model, p_c_list, p_off_list, batch_size=32)
                pvecs = [
                    extract_pose_feature_vector(kp, bbox, rgb_c)
                    for kp, bbox, rgb_c in zip(kps, b_list, rgb_c_list)
                ]
                embs = rgb_encoder.encode(rgb_c_list, batch_size=32)
                pvecs_arr = np.stack(pvecs, axis=0).astype(np.float32)
                y_hn = np.zeros(len(raw_items), dtype=np.int64)
                split_hn = np.array(["train"] * len(raw_items))
                grp_hn = np.array([f"hardneg_{v_idx}"] * len(raw_items))
                flag_hn = np.ones(len(raw_items), dtype=bool)

                np.savez_compressed(
                    hn_cache_path,
                    X_rgb=embs,
                    X_pose=pvecs_arr,
                    y=y_hn,
                    split=split_hn,
                    groups=grp_hn,
                    is_hardneg=flag_hn,
                )

                X_rgb_list.append(embs)
                X_pose_list.append(pvecs_arr)
                y_list.extend(y_hn.tolist())
                split_list.extend(split_hn.tolist())
                group_list.extend(grp_hn.tolist())
                hardneg_list.extend(flag_hn.tolist())
            print(f"        -> {vp.name}: lấy được {len(raw_items)} crop bơi thật (y=0, {time.time() - t_vid:.1f}s)", flush=True)

    X_rgb = np.concatenate(X_rgb_list, axis=0).astype(np.float32)
    X_pose = np.concatenate(X_pose_list, axis=0).astype(np.float32)
    y_arr = np.array(y_list, dtype=np.int64)
    split_arr = np.array(split_list)
    group_arr = np.array(group_list)
    hardneg_arr = np.array(hardneg_list, dtype=bool)

    CACHE_NPZ_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CACHE_NPZ_PATH,
        X_rgb=X_rgb,
        X_pose=X_pose,
        y=y_arr,
        split=split_arr,
        groups=group_arr,
        is_hardneg=hardneg_arr,
    )
    print(f"[OK] Đã lưu cache đặc trưng: {CACHE_NPZ_PATH} ({len(y_arr)} mẫu)")
    return {
        "X_rgb": X_rgb,
        "X_pose": X_pose,
        "y": y_arr,
        "split": split_arr,
        "groups": group_arr,
        "is_hardneg": hardneg_arr,
    }


def make_rgb_clf():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced", random_state=SEED),
    )


def make_pose_clf():
    return HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_depth=6,
        l2_regularization=1.0,
        random_state=SEED,
    )


def compute_oof_probs(X: np.ndarray, y: np.ndarray, groups: np.ndarray, mk_fn, n_splits: int = 5) -> np.ndarray:
    oof = np.zeros(len(y), dtype=np.float64)
    gkf = GroupKFold(n_splits=n_splits)
    for tr, va in gkf.split(X, y, groups):
        clf = mk_fn()
        clf.fit(X[tr], y[tr])
        oof[va] = clf.predict_proba(X[va])[:, 1]
    return oof


def tune_tau_and_weights(
    oof_rgb: np.ndarray,
    oof_pose: np.ndarray,
    y_tr: np.ndarray,
    is_hn: np.ndarray,
) -> tuple[float, float, dict]:
    """Tìm tỷ lệ trộn (w_rgb, w_pose) và ngưỡng tau tối ưu F1 với ràng buộc FPR <= 0.05 trên Hard Negatives."""
    best = None
    has_hn = bool(np.any(is_hn))

    for w_rgb in (0.50, 0.60, 0.65, 0.70):
        oof_fus = w_rgb * oof_rgb + (1.0 - w_rgb) * oof_pose
        ap = float(average_precision_score(y_tr, oof_fus))

        # Ưu tiên các ngưỡng thỏa mãn FPR hard-negative <= 0.05
        candidates = np.linspace(0.25, 0.85, 121)
        best_tau_for_w = None
        for tau in candidates:
            pred = (oof_fus >= tau).astype(int)
            f1 = float(f1_score(y_tr, pred, zero_division=0))
            hn_fpr = float(np.mean(pred[is_hn])) if has_hn else 0.0
            feasible = (hn_fpr <= 0.05) if has_hn else True
            score_key = (1 if feasible else 0, round(f1, 6), round(ap, 6), -hn_fpr)
            if best_tau_for_w is None or score_key > best_tau_for_w[0]:
                best_tau_for_w = (score_key, float(tau), f1, hn_fpr, ap)

        _, tau_sel, f1_sel, hn_fpr_sel, ap_sel = best_tau_for_w
        global_key = (1 if (not has_hn or hn_fpr_sel <= 0.05) else 0, round(f1_sel, 6), round(ap_sel, 6))
        if best is None or global_key > best[0]:
            best = (global_key, float(w_rgb), tau_sel, {"oof_f1": f1_sel, "oof_ap": ap_sel, "hardneg_fpr": hn_fpr_sel})

    return best[1], best[2], best[3]


def evaluate_metrics(y_true: np.ndarray, prob: np.ndarray, tau: float) -> dict:
    pred = (prob >= tau).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "tau": round(float(tau), 4),
        "AUC": round(float(roc_auc_score(y_true, prob)), 4),
        "AP": round(float(average_precision_score(y_true, prob)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "F1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "FPR": round(float(fp / max(fp + tn, 1)), 4),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def train_and_evaluate(data: dict[str, np.ndarray]):
    print("[5/5] Huấn luyện, hiệu chỉnh ngưỡng OOF & kiểm định thống kê...")
    X_rgb = data["X_rgb"]
    X_pose = data["X_pose"]
    y = data["y"]
    split = data["split"]
    groups = data["groups"]
    is_hn = data["is_hardneg"]

    tr_mask = split == "train"
    te_mask = split == "test"

    assert len(set(groups[tr_mask]) & set(groups[te_mask])) == 0, "Train và Test có chung group!"

    Xr_tr, Xp_tr, y_tr, g_tr, hn_tr = X_rgb[tr_mask], X_pose[tr_mask], y[tr_mask], groups[tr_mask], is_hn[tr_mask]
    Xr_te, Xp_te, y_te, g_te = X_rgb[te_mask], X_pose[te_mask], y[te_mask], groups[te_mask]

    oof_r = compute_oof_probs(Xr_tr, y_tr, g_tr, make_rgb_clf, n_splits=5)
    oof_p = compute_oof_probs(Xp_tr, y_tr, g_tr, make_pose_clf, n_splits=5)

    w_rgb, tau_fus, tune_info = tune_tau_and_weights(oof_r, oof_p, y_tr, hn_tr)
    w_pose = round(1.0 - w_rgb, 4)

    # Tìm ngưỡng tốt nhất cho từng nhánh đơn lẻ trên OOF để so sánh công bằng
    def best_single_tau(oof_prob):
        best_t, best_f = 0.5, -1.0
        for t in np.linspace(0.25, 0.85, 121):
            f = float(f1_score(y_tr, (oof_prob >= t).astype(int), zero_division=0))
            if f > best_f:
                best_f, best_t = f, float(t)
        return best_t

    tau_r = best_single_tau(oof_r)
    tau_p = best_single_tau(oof_p)

    # Fit trên tập Train và đánh giá trên Held-out Test
    m_rgb = make_rgb_clf().fit(Xr_tr, y_tr)
    m_pose = make_pose_clf().fit(Xp_tr, y_tr)

    pr_te = m_rgb.predict_proba(Xr_te)[:, 1]
    pp_te = m_pose.predict_proba(Xp_te)[:, 1]
    pf_te = w_rgb * pr_te + w_pose * pp_te

    res = {
        "data_summary": {
            "train_total": int(len(y_tr)),
            "train_drowning": int((y_tr == 1).sum()),
            "train_swimming_pool_v1": int(((y_tr == 0) & (~hn_tr)).sum()),
            "train_hardneg_videos": int(hn_tr.sum()),
            "test_total": int(len(y_te)),
            "test_drowning": int((y_te == 1).sum()),
            "test_swimming": int((y_te == 0).sum()),
            "train_test_group_overlap": 0,
        },
        "weights": {"w_rgb": w_rgb, "w_pose": w_pose, "tune_info": tune_info},
        "rgb": evaluate_metrics(y_te, pr_te, tau_r),
        "pose": evaluate_metrics(y_te, pp_te, tau_p),
        "fusion": evaluate_metrics(y_te, pf_te, tau_fus),
    }

    # Kiểm định McNemar chính xác trên tập Test
    pred_map = {
        "rgb": (pr_te >= tau_r).astype(int),
        "pose": (pp_te >= tau_p).astype(int),
        "fusion": (pf_te >= tau_fus).astype(int),
    }
    cf = pred_map["fusion"] == y_te
    for single_name in ("rgb", "pose"):
        cs = pred_map[single_name] == y_te
        b = int((cf & ~cs).sum())
        c = int((~cf & cs).sum())
        pval = float(binomtest(b, b + c, 0.5).pvalue) if (b + c) > 0 else 1.0
        res[f"mcnemar_fusion_vs_{single_name}"] = {
            "fusion_only_correct": b,
            "single_only_correct": c,
            "p_value": pval,
        }

    # CV 5-fold AUC theo group trên toàn bộ tập dữ liệu (pool_v1 + hardneg)
    gkf5 = GroupKFold(n_splits=5)
    cv_auc = {"rgb": [], "pose": [], "fusion": []}
    for tr, va in gkf5.split(X_rgb, y, groups):
        mr = make_rgb_clf().fit(X_rgb[tr], y[tr]).predict_proba(X_rgb[va])[:, 1]
        mp = make_pose_clf().fit(X_pose[tr], y[tr]).predict_proba(X_pose[va])[:, 1]
        mf = w_rgb * mr + w_pose * mp
        cv_auc["rgb"].append(float(roc_auc_score(y[va], mr)))
        cv_auc["pose"].append(float(roc_auc_score(y[va], mp)))
        cv_auc["fusion"].append(float(roc_auc_score(y[va], mf)))

    res["cv5_auc"] = {
        k: {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4)}
        for k, v in cv_auc.items()
    }

    EVAL_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVAL_JSON_PATH.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Đã lưu kết quả đánh giá tại: {EVAL_JSON_PATH}")
    print("     Held-out Test Fusion:", res["fusion"])
    print("     Held-out Test RGB   :", res["rgb"])
    print("     Held-out Test Pose  :", res["pose"])
    print("     McNemar fusion vs rgb :", res["mcnemar_fusion_vs_rgb"])
    print("     McNemar fusion vs pose:", res["mcnemar_fusion_vs_pose"])
    print("     CV5 AUC:", res["cv5_auc"])

    # Huấn luyện mô hình sản phẩm cuối cùng trên toàn bộ pool_v1 đã chọn + 4 video hard-negative
    # (4 video đánh giá thực tế & Drowning PSA vẫn hoàn toàn đứng ngoài 100%)
    oof_all_r = compute_oof_probs(X_rgb, y, groups, make_rgb_clf, n_splits=5)
    oof_all_p = compute_oof_probs(X_pose, y, groups, make_pose_clf, n_splits=5)
    w_rgb_prod, tau_prod, prod_tune = tune_tau_and_weights(oof_all_r, oof_all_p, y, is_hn)
    w_pose_prod = round(1.0 - w_rgb_prod, 4)

    prod_rgb_model = make_rgb_clf().fit(X_rgb, y)
    prod_pose_model = make_pose_clf().fit(X_pose, y)

    PRODUCT_JOBLIB_PATH.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "rgb_model": prod_rgb_model,
        "pose_model": prod_pose_model,
        "w_rgb": float(w_rgb_prod),
        "w_pose": float(w_pose_prod),
        "tau": float(tau_prod),
        "pose_dim": 62,
        "backbone": "facebook/dinov2-small",
        "classes": ["swimming", "drowning"],
        "product_train_scope": "pool_v1_sampled_all + 4_hardneg_videos (4 eval videos + Drowning PSA strictly excluded)",
        "product_oof_tune": prod_tune,
        "eval_summary": res,
    }
    joblib.dump(bundle, PRODUCT_JOBLIB_PATH)
    print(f"[OK] Đã lưu mô hình sản phẩm: {PRODUCT_JOBLIB_PATH} | w_rgb={w_rgb_prod}, w_pose={w_pose_prod}, tau={tau_prod:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện Two-Stream Behavior Classifier (DINOv2 + Pose GBDT)")
    parser.add_argument("--use-cache", action="store_true", help="Nạp lại datasets/behavior_feats.npz nếu đã có")
    args = parser.parse_args()

    torch.set_num_threads(max(2, (os.cpu_count() or 4) // 2))
    if args.use_cache and CACHE_NPZ_PATH.exists():
        print(f"[Cache] Đang nạp đặc trưng từ {CACHE_NPZ_PATH} ...")
        npz = np.load(CACHE_NPZ_PATH, allow_pickle=False)
        data = {k: npz[k] for k in npz.files}
    else:
        data = build_and_extract_features()

    train_and_evaluate(data)


if __name__ == "__main__":
    main()
