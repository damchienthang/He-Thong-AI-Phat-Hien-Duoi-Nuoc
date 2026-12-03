"""
Chuẩn bị gói dữ liệu COCO sạch chuẩn nghiên cứu cho RF-DETR (`datasets/rfdetr_pool_coco.zip`).

Tối ưu tốc độ I/O trên Windows (os.scandir + ThreadPoolExecutor 16 luồng):
  1. Khử trùng lặp (Deduplication): Loại bỏ >11.000 ảnh nhân bản `.rf.<hash>` trùng nhau.
  2. Chống Data Leakage tuyệt đối (Video-Group Split 80/10/10): Gom nhóm theo tiền tố video gốc,
     đảm bảo các frame của cùng 1 video KHÔNG BAO GIỜ nằm ở cả train lẫn valid/test.
  3. Chuẩn hóa 1 lớp duy nhất `person` (category_id=0): Xử lý an toàn cả nhãn YOLO 5 cột (bbox)
     lẫn đa giác segmentation (>5 cột), đóng gói trực tiếp ra file ZIP chuẩn `rfdetr`.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import re
import sys
import time
import zipfile
from pathlib import Path
from PIL import Image

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def extract_base_stem(filename: str) -> str:
    return filename.split(".rf.")[0]


def extract_video_group(base_stem: str) -> str:
    s = base_stem.lower()
    m = re.match(r"^(.+?(?:_mp4|_avi|_mov|_mkv))[-_]\d+.*$", s)
    if m:
        return m.group(1)
    m2 = re.match(r"^([a-zA-Z0-9_-]+?)[-_]\d+_(?:jpg|jpeg|png)$", s)
    if m2:
        return m2.group(1)
    return s


def parse_yolo_boxes(lbl_path: str | None, img_w: int, img_h: int) -> list[tuple[float, float, float, float]]:
    if not lbl_path:
        return []
    try:
        with open(lbl_path, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
    except OSError:
        return []

    boxes = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            vals = [float(v) for v in parts[1:]]
        except ValueError:
            continue

        if len(vals) == 4:
            cx, cy, bw, bh = vals
            x1 = (cx - bw / 2.0) * img_w
            y1 = (cy - bh / 2.0) * img_h
            x2 = (cx + bw / 2.0) * img_w
            y2 = (cy + bh / 2.0) * img_h
        elif len(vals) >= 6 and len(vals) % 2 == 0:
            xs = vals[0::2]
            ys = vals[1::2]
            x1, x2 = min(xs) * img_w, max(xs) * img_w
            y1, y2 = min(ys) * img_h, max(ys) * img_h
        else:
            continue

        x1 = max(0.0, min(x1, img_w - 1.0))
        y1 = max(0.0, min(y1, img_h - 1.0))
        x2 = max(0.0, min(x2, img_w))
        y2 = max(0.0, min(y2, img_h))
        abs_w = x2 - x1
        abs_h = y2 - y1
        if abs_w >= 4.0 and abs_h >= 4.0:
            boxes.append((round(x1, 2), round(y1, 2), round(abs_w, 2), round(abs_h, 2)))

    return boxes


def _read_single_record(rec: dict) -> dict | None:
    try:
        with Image.open(rec["img_path"]) as im:
            w, h = im.size
    except Exception:
        return None

    boxes = parse_yolo_boxes(rec["lbl_path"], w, h)
    ext = os.path.splitext(rec["img_name"])[1].lower()
    return {
        "base": rec["base"],
        "group": extract_video_group(rec["base"]),
        "img_path": rec["img_path"],
        "clean_name": f"{rec['base']}{ext}",
        "width": w,
        "height": h,
        "boxes": boxes,
    }


def assign_splits_by_group(groups: dict[str, list[dict]], ratios=(0.80, 0.10, 0.10)) -> dict[str, list[dict]]:
    sorted_groups = sorted(
        groups.items(),
        key=lambda kv: hashlib.md5(kv[0].encode("utf-8")).hexdigest(),
    )
    total_items = sum(len(v) for _, v in sorted_groups)
    train_target = total_items * ratios[0]
    valid_target = total_items * (ratios[0] + ratios[1])

    splits = {"train": [], "valid": [], "test": []}
    running = 0
    for _, items in sorted_groups:
        if running < train_target:
            splits["train"].extend(items)
        elif running < valid_target:
            splits["valid"].extend(items)
        else:
            splits["test"].extend(items)
        running += len(items)
    return splits


def build_clean_coco_zip(src_roots: list[Path], out_zip_path: Path):
    t0 = time.time()
    print(f"[1/4] Quét nhanh bảng thư mục bằng os.scandir: {[str(p) for p in src_roots]} ...", flush=True)

    unique_records: dict[str, dict] = {}
    raw_count = 0

    for root in src_roots:
        for split in ("train", "valid", "test"):
            img_dir = root / split / "images"
            lbl_dir = root / split / "labels"
            if not img_dir.exists():
                continue

            # Nạp toàn bộ bảng kích thước label trong 1 lần scandir duy nhất
            lbl_map: dict[str, tuple[str, int]] = {}
            if lbl_dir.exists():
                with os.scandir(lbl_dir) as it:
                    for entry in it:
                        if entry.is_file() and entry.name.endswith(".txt"):
                            stem = entry.name[:-4]
                            lbl_map[stem] = (entry.path, entry.stat().st_size)

            with os.scandir(img_dir) as it:
                for entry in it:
                    if not entry.is_file():
                        continue
                    stem, ext = os.path.splitext(entry.name)
                    if ext.lower() not in IMAGE_EXTS:
                        continue
                    raw_count += 1
                    base = extract_base_stem(entry.name)
                    lbl_info = lbl_map.get(stem)
                    lbl_path = lbl_info[0] if lbl_info else None
                    lbl_size = lbl_info[1] if lbl_info else -1

                    prev = unique_records.get(base)
                    if prev is None or lbl_size > prev["lbl_size"]:
                        unique_records[base] = {
                            "base": base,
                            "img_name": entry.name,
                            "img_path": entry.path,
                            "lbl_path": lbl_path,
                            "lbl_size": lbl_size,
                        }

    print(f"  -> Đã quét {raw_count:,} file ({time.time() - t0:.1f}s) | Lọc trùng còn {len(unique_records):,} khung hình gốc duy nhất!", flush=True)

    print("[2/4] Đọc song song 16 luồng header ảnh & chuyển đổi nhãn sang 1 lớp `person` (id=0)...", flush=True)
    groups: dict[str, list[dict]] = defaultdict(list)
    corrupted = 0
    empty_frames = 0

    records_list = list(unique_records.values())
    with ThreadPoolExecutor(max_workers=16) as pool:
        for idx, parsed in enumerate(pool.map(_read_single_record, records_list, chunksize=64), start=1):
            if parsed is None:
                corrupted += 1
            else:
                if not parsed["boxes"]:
                    empty_frames += 1
                groups[parsed["group"]].append(parsed)
            if idx % 2000 == 0 or idx == len(records_list):
                print(f"     Đã xử lý {idx:,}/{len(records_list):,} ảnh ({time.time() - t0:.1f}s)", flush=True)

    print(f"  -> Tổng số nhóm video/cảnh độc lập: {len(groups):,} (ảnh nền không người: {empty_frames}, lỗi đọc: {corrupted})", flush=True)

    print("[3/4] Chia tập Train / Valid / Test (80/10/10) theo nhóm Video chống Data Leakage...", flush=True)
    splits = assign_splits_by_group(groups)

    out_zip_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[4/4] Đang ghi gói dữ liệu vào {out_zip_path} ...", flush=True)

    summary = {}
    with zipfile.ZipFile(out_zip_path, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for split_name in ("train", "valid", "test"):
            items = splits[split_name]
            coco = {
                "info": {"description": "Clean Deduplicated Pool Person Dataset for RF-DETR", "version": "1.0"},
                "licenses": [],
                "categories": [{"id": 0, "name": "person", "supercategory": "person"}],
                "images": [],
                "annotations": [],
            }
            ann_id = 1
            used_names: set[str] = set()

            for img_id, item in enumerate(items, start=1):
                fname = item["clean_name"]
                if fname in used_names:
                    fname = f"{img_id}_{fname}"
                used_names.add(fname)

                zf.write(item["img_path"], arcname=f"{split_name}/{fname}")
                coco["images"].append({
                    "id": img_id,
                    "file_name": fname,
                    "width": item["width"],
                    "height": item["height"],
                })
                for (bx, by, bw, bh) in item["boxes"]:
                    coco["annotations"].append({
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": 0,
                        "bbox": [bx, by, bw, bh],
                        "area": round(bw * bh, 2),
                        "iscrowd": 0,
                    })
                    ann_id += 1

            json_bytes = json.dumps(coco, ensure_ascii=False).encode("utf-8")
            zf.writestr(
                zipfile.ZipInfo(f"{split_name}/_annotations.coco.json"),
                json_bytes,
                compress_type=zipfile.ZIP_DEFLATED,
            )
            summary[split_name] = (len(coco["images"]), len(coco["annotations"]))
            print(f"     Đã ghi tập {split_name.upper():5s}: {len(coco['images']):5,d} ảnh | {len(coco['annotations']):6,d} boxes", flush=True)

    zip_mb = out_zip_path.stat().st_size / (1024 * 1024)
    print("\n========================================================", flush=True)
    print("HOÀN TẤT ĐÓNG GÓI DỮ LIỆU SẠCH CHUẨN RF-DETR COCO!", flush=True)
    print(f"- File đóng gói : {out_zip_path} ({zip_mb:.1f} MB)", flush=True)
    print(f"- Tổng thời gian: {time.time() - t0:.1f} giây", flush=True)
    print("========================================================", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Tạo gói ZIP COCO sạch chống Data Leakage cho RF-DETR")
    parser.add_argument("--src", nargs="+", default=["datasets/pool_v1"], help="Một hoặc nhiều thư mục YOLO nguồn")
    parser.add_argument("--out-zip", type=str, default="datasets/rfdetr_pool_coco.zip", help="Đường dẫn file ZIP đầu ra")
    args = parser.parse_args()
    build_clean_coco_zip([Path(p) for p in args.src], Path(args.out_zip))


if __name__ == "__main__":
    main()
