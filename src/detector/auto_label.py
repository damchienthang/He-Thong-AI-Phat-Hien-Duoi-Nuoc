"""
Auto-Labeling Script cho Phase 1 (Chuẩn bị dữ liệu fine-tune RF-DETR).
Tự động khoanh sẵn Bounding Box lớp `person` (id=0) cho ảnh hồ bơi, xuất đồng thời:
  1. YOLO format: <output>/labels/<tên_ảnh>.txt  (import nhanh vào Roboflow / CVAT / LabelImg)
  2. COCO JSON  : <output>/_annotations.coco.json (định dạng trực tiếp để train RF-DETR)
  3. Ảnh preview: <output>/preview/ (xem nhanh chất lượng box trước khi chỉnh tay)

Ưu tiên backend:
  - --backend rfdetr (nếu đã cài `pip install rfdetr` - độ nhạy tốt hơn dưới nước)
  - --backend yolo   (mặc định fallback dùng weights/yolov8n-pose.pt có sẵn trên máy)

Cách chạy ví dụ:
  python src/detector/auto_label.py --images datasets/new_dataset/frame --conf 0.18 --preview 20
"""
import argparse
import json
import time
from pathlib import Path
import cv2
import numpy as np


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_YOLO_WEIGHTS = PROJECT_ROOT / "weights" / "yolov8n-pose.pt"


def compute_iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def apply_nms(boxes_scores: list[tuple[list[float], float]], iou_thresh: float = 0.45):
    """Loại bỏ các bbox trùng đè lên cùng 1 người."""
    boxes_scores.sort(key=lambda x: x[1], reverse=True)
    kept = []
    for box, score in boxes_scores:
        if all(compute_iou(box, k_box) <= iou_thresh for k_box, _ in kept):
            kept.append((box, score))
    return kept


def load_detector(backend: str, weights: str | None):
    if backend == "rfdetr":
        try:
            from rfdetr import RFDETRLarge
            model = RFDETRLarge()
            print("[INFO] Đang dùng backend: RF-DETR Large")
            return "rfdetr", model
        except ImportError:
            print("[WARN] Chưa cài `rfdetr` (pip install rfdetr). Chuyển sang YOLO có sẵn...")

    from ultralytics import YOLO
    w_path = weights if weights else (str(DEFAULT_YOLO_WEIGHTS) if DEFAULT_YOLO_WEIGHTS.exists() else "yolov8n-pose.pt")
    model = YOLO(w_path)
    print(f"[INFO] Đang dùng backend: YOLO ({w_path})")
    return "yolo", model


def predict_person_boxes(backend: str, model, img_bgr: np.ndarray, conf: float, iou: float):
    """Trả về danh sách [( [x1, y1, x2, y2], score ), ...] chỉ cho lớp person."""
    candidates = []
    if backend == "rfdetr":
        from PIL import Image
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        detections = model.predict(Image.fromarray(rgb), threshold=conf)
        # COCO class_id cho person trong RF-DETR là 1
        for xyxy, score, cls_id in zip(detections.xyxy, detections.confidence, detections.class_id):
            if int(cls_id) == 1:
                candidates.append(([float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])], float(score)))
    else:
        results = model.predict(img_bgr, conf=conf, iou=iou, classes=[0], verbose=False)
        if results and results[0].boxes is not None:
            for b in results[0].boxes:
                x1, y1, x2, y2 = b.xyxy[0].cpu().numpy().tolist()
                score = float(b.conf[0].cpu().numpy())
                candidates.append(([x1, y1, x2, y2], score))

    return apply_nms(candidates, iou_thresh=iou)


def main():
    parser = argparse.ArgumentParser(description="Auto-label ảnh hồ bơi ra định dạng YOLO + COCO JSON cho RF-DETR")
    parser.add_argument("--images", type=str, default=str(PROJECT_ROOT / "datasets" / "new_dataset" / "frame"), help="Thư mục chứa ảnh cần gán nhãn")
    parser.add_argument("--output", type=str, default=str(PROJECT_ROOT / "datasets" / "new_dataset" / "auto_labeled"), help="Thư mục lưu labels & COCO JSON")
    parser.add_argument("--backend", choices=["yolo", "rfdetr"], default="yolo", help="Model dùng để auto-label")
    parser.add_argument("--weights", type=str, default=None, help="Đường dẫn weights tùy chọn")
    parser.add_argument("--conf", type=float, default=0.18, help="Ngưỡng confidence (đặt thấp 0.15-0.20 để bắt người dưới nước)")
    parser.add_argument("--iou", type=float, default=0.45, help="Ngưỡng NMS loại bỏ box trùng")
    parser.add_argument("--preview", type=int, default=20, help="Số lượng ảnh vẽ box lưu vào thư mục preview để kiểm tra")
    parser.add_argument("--limit", type=int, default=0, help="Giới hạn số ảnh chạy thử (0 = chạy toàn bộ)")
    args = parser.parse_args()

    img_dir = Path(args.images)
    out_dir = Path(args.output)
    lbl_dir = out_dir / "labels"
    prev_dir = out_dir / "preview"
    lbl_dir.mkdir(parents=True, exist_ok=True)
    if args.preview > 0:
        prev_dir.mkdir(parents=True, exist_ok=True)

    img_files = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if args.limit > 0:
        img_files = img_files[:args.limit]

    if not img_files:
        print(f"Không tìm thấy ảnh nào tại: {img_dir}")
        return

    backend, model = load_detector(args.backend, args.weights)

    coco = {
        "info": {"description": "Pool Person Auto-Labeled Dataset for RF-DETR"},
        "licenses": [],
        "categories": [{"id": 0, "name": "person", "supercategory": "person"}],
        "images": [],
        "annotations": [],
    }

    ann_id = 1
    total_boxes = 0
    empty_images = 0
    t0 = time.time()

    print(f"Bắt đầu auto-label {len(img_files)} ảnh (conf={args.conf}, iou={args.iou})...")

    for idx, img_path in enumerate(img_files, start=1):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        boxes_scores = predict_person_boxes(backend, model, img, args.conf, args.iou)
        if not boxes_scores:
            empty_images += 1

        # 1. Ghi ảnh vào COCO
        coco["images"].append({
            "id": idx,
            "file_name": img_path.name,
            "width": w,
            "height": h,
        })

        # 2. Ghi YOLO txt & COCO annotations
        yolo_lines = []
        vis_img = img.copy() if idx <= args.preview else None

        for (x1, y1, x2, y2), score in boxes_scores:
            x1 = max(0.0, min(x1, w - 1))
            y1 = max(0.0, min(y1, h - 1))
            x2 = max(0.0, min(x2, w - 1))
            y2 = max(0.0, min(y2, h - 1))
            bw, bh = x2 - x1, y2 - y1
            if bw < 4 or bh < 4:
                continue

            # YOLO normalized cx, cy, bw, bh
            cx = (x1 + bw / 2.0) / w
            cy = (y1 + bh / 2.0) / h
            yolo_lines.append(f"0 {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}")

            # COCO annotation
            coco["annotations"].append({
                "id": ann_id,
                "image_id": idx,
                "category_id": 0,
                "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                "area": round(bw * bh, 2),
                "iscrowd": 0,
            })
            ann_id += 1
            total_boxes += 1

            if vis_img is not None:
                cv2.rectangle(vis_img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 220, 0), 2)
                cv2.putText(vis_img, f"person {score:.2f}", (int(x1), max(15, int(y1) - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 2)

        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        lbl_path.write_text("\n".join(yolo_lines), encoding="utf-8")

        if vis_img is not None:
            cv2.imwrite(str(prev_dir / img_path.name), vis_img)

        if idx % 100 == 0 or idx == len(img_files):
            elapsed = time.time() - t0
            fps = idx / max(elapsed, 1e-5)
            print(f"  [{idx}/{len(img_files)}] {fps:.1f} ảnh/s | Tổng box: {total_boxes} | Ảnh chưa bắt được: {empty_images}")

    coco_path = out_dir / "_annotations.coco.json"
    coco_path.write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== HOÀN TẤT AUTO-LABEL ===")
    print(f"- Nhãn YOLO : {lbl_dir}")
    print(f"- Nhãn COCO : {coco_path} (dùng trực tiếp cho RF-DETR)")
    if args.preview > 0:
        print(f"- Ảnh xem trước: {prev_dir}")
    print(f"- Tổng số box : {total_boxes} | Ảnh trống (cần rà kỹ): {empty_images}/{len(img_files)}")


if __name__ == "__main__":
    main()
