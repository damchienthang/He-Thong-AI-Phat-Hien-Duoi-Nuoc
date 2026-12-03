"""Chay khoi phat hien + theo doi + trich dac trung tren video cua ban (1 anh/giay), luu log de mo phong luat canh bao."""
import sys, glob, os, time, pickle
import cv2, numpy as np, torch
from PIL import Image
sys.path.insert(0, "/home/claude/drowning_guard")
from dg.features import crop_person, RGBEncoder, PoseEncoder
import supervision as sv
from trackers import ByteTrackTracker
from rfdetr import RFDETRMedium

torch.set_num_threads(2)
FPS_S = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
VID = os.environ.get("VID_DIR", "/home/claude/dd/vid_in")
det, rgb, pose = RFDETRMedium(), RGBEncoder(), PoseEncoder()
os.makedirs("/home/claude/dd/vidlogs", exist_ok=True)
for path in sorted(glob.glob(f"{VID}/*.mp4")):
    name = os.path.basename(path)
    out = f"/home/claude/dd/vidlogs/{name}.pkl"
    if os.path.exists(out):
        continue
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(fps / FPS_S)))
    tracker = ByteTrackTracker(lost_track_buffer=5, frame_rate=FPS_S, track_activation_threshold=0.5, minimum_consecutive_frames=1)
    frames = []; t0 = time.time(); i = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % step == 0:
            ok, bgr = cap.retrieve()
            if not ok:
                break
            img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            d = det.predict(img, threshold=0.5)
            d = d[d.class_id == 1] if len(d) else d
            d = tracker.update(d)
            d = d[d.tracker_id >= 0] if len(d) else d
            boxes = d.xyxy.tolist() if len(d) else []
            ids = d.tracker_id.tolist() if len(d) else []
            crops = [crop_person(img, b) for b in boxes]
            whs = [(b[2] - b[0], b[3] - b[1]) for b in boxes]
            frames.append({"t": i / fps, "W": img.width, "H": img.height, "ids": ids, "boxes": boxes,
                           "rgb": rgb(crops), "pose": pose(crops, whs)})
        i += 1
    pickle.dump({"name": name, "fps": fps, "frames": frames, "sec_total": time.time() - t0}, open(out, "wb"))
    print(name, len(frames), "frames", round(time.time() - t0), "s", flush=True)
print("ALL DONE")
