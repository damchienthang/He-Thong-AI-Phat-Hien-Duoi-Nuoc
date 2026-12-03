"""Demo tren anh kiem tra (khong dung de huan luyen): phat hien + phan loai tung anh, ghep thanh video trinh chieu."""
import sys, json, random
import numpy as np, cv2, torch
from PIL import Image
sys.path.insert(0, "/home/claude/drowning_guard")
from sklearn.model_selection import GroupShuffleSplit
from dg.pipeline import DrowningGuard, Config
from run_video import draw

torch.set_num_threads(2)
D = np.load("/home/claude/dd/train_feats.npz")
y, img = D["y"], D["img"]
groups = np.array([int(n) // 100 for n in img])
_, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(y, y, groups))
test_imgs = sorted(set(img[te]))
meta = {m["name"]: m for m in json.load(open("/home/claude/dd/meta.json"))}
random.seed(3)
drown = [n for n in test_imgs if any(l[0] == 2 for l in meta[n]["labels"])]
other = [n for n in test_imgs if n not in drown]
pick = random.sample(drown, 14) + random.sample(other, 10)
random.shuffle(pick)
# mo hinh demo anh: dung bo phan loai huan luyen KHONG co anh kiem tra
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
tr = np.setdiff1d(np.arange(len(y)), te)
bundle = {"rgb": make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000)).fit(D["X_rgb"][tr], y[tr]),
          "pose": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(D["X_pose"][tr], y[tr]),
          "tau": json.load(open("/root/claude-science-work/claude-042486f3/results/tn2_results.json"))["fusion"]["tau"]}
joblib.dump(bundle, "/home/claude/dd/clf_trainonly.joblib")
g = DrowningGuard("/home/claude/dd/clf_trainonly.joblib", Config())
writer = None
for n in pick:
    im = Image.open(f"/home/claude/dd/images/{n}.jpg").convert("RGB").resize((1280, 720))
    d = g.det.predict(im, threshold=0.5)
    d = d[d.class_id == 1] if len(d) else d
    boxes = d.xyxy.tolist() if len(d) else []
    _, _, pf = g.probs(im, boxes)
    people = [{"id": i + 1, "box": b, "p_drown": float(p[2]), "cls": int(np.argmax(p)), "state": 2 if p[2] >= g.cfg.tau else (1 if p[2] >= 0.6 * g.cfg.tau else 0)}
              for i, (b, p) in enumerate(zip(boxes, pf))]
    alarms = [{"id": p["id"], "type": "ảnh tĩnh"} for p in people if p["state"] == 2]
    fr = cv2.cvtColor(np.asarray(draw(im, people, alarms, 0.0)), cv2.COLOR_RGB2BGR)
    cv2.putText(fr, f"anh kiem tra {n}", (1000, 705), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    if writer is None:
        writer = cv2.VideoWriter("/home/claude/demo/demo_images_raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 1, (1280, 720))
    for _ in range(2):
        writer.write(fr)
    cv2.imwrite(f"/home/claude/demo/img_{n}.jpg", fr)
writer.release()
print("done", pick)
