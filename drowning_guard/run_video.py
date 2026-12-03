"""Chay DrowningGuard tren 1 video (hoac webcam/RTSP) va xuat video co chu thich + nhat ky canh bao.

Vi du:
    python run_video.py --input video.mp4 --output ket_qua.mp4 --fps 3
    python run_video.py --input 0 --show            # webcam
"""
import argparse, json, time
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
from dg.pipeline import DrowningGuard, Config, CLASSES

COLORS = {0: (40, 180, 60), 1: (255, 170, 0), 2: (230, 30, 30)}


def font(size):
    for p in ["DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "arial.ttf"]:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw(img, people, alarms_active, t):
    d = ImageDraw.Draw(img)
    f = font(max(14, img.width // 70))
    for p in people:
        c = COLORS[p["state"]]
        x1, y1, x2, y2 = p["box"]
        d.rectangle([x1, y1, x2, y2], outline=c, width=max(3, img.width // 400))
        label = f"ID {p['id']} · {CLASSES[p['cls']]} · {p['p_drown']:.2f}"
        tw = d.textlength(label, font=f)
        d.rectangle([x1, y1 - f.size - 6, x1 + tw + 8, y1], fill=c)
        d.text((x1 + 4, y1 - f.size - 4), label, fill=(255, 255, 255), font=f)
    d.text((10, img.height - f.size - 10), f"t = {t:6.1f} s", fill=(255, 255, 255), font=f, stroke_width=2, stroke_fill=(0, 0, 0))
    if alarms_active:
        msg = "CẢNH BÁO ĐUỐI NƯỚC: " + ", ".join(f"ID {a['id']} ({a['type']})" for a in alarms_active)
        size = max(18, img.width // 45)
        fb = font(size)
        while size > 10 and d.textlength(msg, font=fb) > img.width - 20:
            size -= 1; fb = font(size)
        d.rectangle([0, 0, img.width, fb.size + 16], fill=(200, 0, 0))
        d.text((10, 8), msg, fill=(255, 255, 255), font=fb)
    return img


def process(inp, out_path=None, fps_proc=3.0, model="models/classifier.joblib", detector="medium", show=False, hold_s=4.0):
    guard = DrowningGuard(model, Config(), detector=detector)
    src = int(inp) if str(inp).isdigit() else inp
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(1, int(round(fps / fps_proc)))
    guard.reset(fps=fps / step)
    writer, i, shown, log = None, 0, [], []
    t_start = time.time()
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % step:
            i += 1; continue
        ok, bgr = cap.retrieve()
        if not ok:
            break
        t = i / fps
        img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        people, new = guard.step(img, t)
        log += new
        shown = [a for a in shown + new if t - a["t"] <= hold_s]
        frame = cv2.cvtColor(np.asarray(draw(img, people, shown, t)), cv2.COLOR_RGB2BGR)
        if out_path:
            if writer is None:
                writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps / step, (frame.shape[1], frame.shape[0]))
            writer.write(frame)
        if show:
            cv2.imshow("DrowningGuard", frame)
            if cv2.waitKey(1) == 27:
                break
        i += 1
    if writer:
        writer.release()
    cap.release()
    return log, time.time() - t_start


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output")
    ap.add_argument("--fps", type=float, default=3.0, help="so anh xu ly moi giay")
    ap.add_argument("--model", default="models/classifier.joblib")
    ap.add_argument("--detector", default="medium", choices=["medium", "small", "nano"])
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    log, sec = process(a.input, a.output, a.fps, a.model, a.detector, a.show)
    print(json.dumps({"alarms": log, "seconds": round(sec, 1)}, ensure_ascii=False, indent=1))
