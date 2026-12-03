"""Giao dien demo: tai video len -> nhan video co khung, ID, canh bao + bang nhat ky.

Chay:  python app.py   roi mo http://127.0.0.1:7860
"""
import os, tempfile
import gradio as gr
from run_video import process


def run(video, fps, detector):
    if video is None:
        return None, []
    out = os.path.join(tempfile.mkdtemp(), "ket_qua.mp4")
    log, sec = process(video, out, fps_proc=fps, detector=detector)
    rows = [[f"{a['t']:.1f}", a["id"], a["type"], f"{a['p']:.2f}"] for a in log]
    return out, rows


with gr.Blocks(title="DrowningGuard – Phát hiện đuối nước") as demo:
    gr.Markdown("# DrowningGuard – Phát hiện sớm đuối nước từ video\n"
                "Hệ thống chỉ **hỗ trợ** nhân viên cứu hộ, không thay thế người trực bể bơi.")
    with gr.Row():
        with gr.Column():
            vin = gr.Video(label="Video đầu vào")
            fps = gr.Slider(1, 10, value=3, step=1, label="Số ảnh xử lý mỗi giây")
            det = gr.Radio(["nano", "small", "medium"], value="small", label="Bộ phát hiện RF-DETR (nano nhanh nhất)")
            btn = gr.Button("Phân tích", variant="primary")
        with gr.Column():
            vout = gr.Video(label="Kết quả")
            tbl = gr.Dataframe(headers=["Thời điểm (s)", "ID", "Loại cảnh báo", "Điểm nguy cơ"], label="Nhật ký cảnh báo")
    btn.click(run, [vin, fps, det], [vout, tbl])

if __name__ == "__main__":
    demo.launch()
