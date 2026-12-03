# Hệ thống AI Phát hiện Đuối nước (Two-Stream Gated Pipeline + Safety Net)

## Cấu trúc thư mục

```text
├── app/                     # Ứng dụng WebDemo hiện tại (FastAPI + Frontend)
│   ├── backend/             # main.py, model_inference.py
│   └── frontend/            # index.html, app.js, style.css, samples/
├── src/                     # Mã nguồn cốt lõi cho kiến trúc cải tiến mới
│   ├── roi/                 # Phase 1: Phân vùng hồ bơi (Lòng hồ | Mép hồ | Bờ khô)
│   ├── detector/            # Phase 1: RF-DETR Large + Tiling/SAHI
│   ├── tracker/             # Phase 2: BoT-SORT + ReID + quản lý quỹ đạo
│   ├── behavior/            # Phase 3: RTMPose -> PoseC3D + Gated RGB (Late Fusion)
│   └── safety_net/          # Phase 2: Lưới an toàn chống ID-Switch
├── datasets/                # Tập dữ liệu huấn luyện
│   └── pool_v1/             # Dataset gốc (train/valid/test)
├── weights/                 # Trọng số mô hình (.pt, .pth) & metrics
├── notebooks/               # Notebook huấn luyện trên Google Colab GPU
├── docs/                    # Tài liệu, slide bài giảng
└── CHAY_CHUONG_TRINH.bat    # Khởi chạy nhanh WebDemo (http://localhost:8000)
```

## Chạy nhanh WebDemo
Nhấp đúp vào `CHAY_CHUONG_TRINH.bat` và mở trình duyệt tại `http://localhost:8000`.
