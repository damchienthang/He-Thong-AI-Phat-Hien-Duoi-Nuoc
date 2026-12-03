# DrowningGuard – Phát hiện sớm đuối nước từ video

Sản phẩm mẫu của đề tài NCKH "Phát hiện sớm đuối nước từ video giám sát bằng học sâu phân tích hành vi theo thời gian".
**Hệ thống chỉ hỗ trợ nhân viên cứu hộ, không thay thế người trực bể bơi.**

## Kiến trúc

1. **Phát hiện người:** RF-DETR (trọng số COCO, lớp "người").
2. **Theo dõi:** ByteTrack (thư viện `trackers`), gán mã ID cho từng người.
3. **Hai luồng đặc trưng cho mỗi người:**
   - Luồng hình ảnh RGB: vector 384 chiều từ DINOv2-small trên vùng cắt quanh người.
   - Luồng khung xương: 17 điểm khung xương (YOLO26s-pose) và 9 đặc trưng suy ra (góc thân, đầu so với vai, cổ tay so với vai…).
4. **Bộ phân loại 3 lớp** (bơi / đạp nước / đuối nước) cho từng luồng, gộp muộn bằng trung bình xác suất.
5. **Cảnh báo theo thời gian:** báo khi trong 5 giây gần nhất có ít nhất 3 lần xác suất đuối nước ≥ ngưỡng τ và trung bình ≥ τ.
6. **Luật mất dấu:** người đang có điểm nguy cơ cao mà biến mất giữa khung hình quá 5 giây thì báo động.

## Cài đặt

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Lần chạy đầu tiên sẽ tự tải trọng số RF-DETR, YOLO26s-pose và DINOv2-small (cần Internet).

## Sử dụng

Giao diện web:

```bash
python app.py        # mở http://127.0.0.1:7860
```

Dòng lệnh:

```bash
python run_video.py --input video.mp4 --output ket_qua.mp4 --fps 3
python run_video.py --input 0 --show                     # webcam
python run_video.py --input rtsp://... --show --detector nano
```

Kết quả gồm video có khung màu (xanh: bình thường, cam: nghi vấn, đỏ: cảnh báo), ID, lớp dự đoán, điểm nguy cơ, và nhật ký cảnh báo dạng JSON.

Trên CPU, nên chọn `--detector nano` hoặc `small` và `--fps 2–3`. Có GPU thì dùng `medium`.

## Dữ liệu huấn luyện và giới hạn

- Bộ phân loại được huấn luyện trên 5.357 người (1.987 đuối nước) cắt từ 3.509 ảnh của bộ dữ liệu công khai [SKPalu/drowning-detection-dataset](https://github.com/SKPalu/drowning-detection-dataset). Đuối nước trong bộ này là cảnh dàn dựng ở bể bơi trong nhà. Bộ dữ liệu không ghi giấy phép, nên chỉ dùng cho nghiên cứu.
- Chưa được kiểm chứng trên tình huống đuối nước thật, và chưa được kiểm chứng trên camera giám sát tại bể bơi ở Việt Nam.
- Luật mất dấu giả định camera cố định. Với video đã cắt ghép (YouTube), mỗi lần chuyển cảnh có thể gây báo động giả.

## Kết quả đo (01–02/12/2026, CPU 2 nhân)

Chi tiết trong thư mục `results/`; mã thực nghiệm trong `experiments/` và `results/notebook.ipynb`.

| Thực nghiệm | Kết quả |
|---|---|
| TN2 – phân loại đuối nước trên 1.258 người của tập kiểm tra (474 đuối nước) | Gộp hai luồng: AUC 0,984, F1 0,919. Chỉ RGB: AUC 0,983, F1 0,915. Chỉ khung xương: AUC 0,971, F1 0,896 |
| Khối phát hiện RF-DETR Medium (chưa tinh chỉnh) | Tìm thấy 92,1% người đang bơi nhưng chỉ 70,3% người đuối nước |
| TN1 – báo động giả trên 72,4 phút video bơi bình thường | Cảnh báo từng khung hình: 236 lần/giờ. Cảnh báo theo thời gian: 106 lần/giờ |
| TN3 – thêm luật mất dấu | 206 lần/giờ: video YouTube cắt ghép làm người "biến mất" ở mỗi lần chuyển cảnh |

Mức báo động giả còn rất xa mục tiêu ≤ 1 lần/giờ. Lý do là dữ liệu huấn luyện (bể trong nhà, camera cố định) khác xa video thử (quay cận cảnh, dưới nước). Cần tinh chỉnh trên camera thật của bể bơi trước khi dùng.
