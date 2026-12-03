"""Trich anh da chon tu partial clone, thu nho (canh dai toi da 1280), luu kem nhan."""
import json, os, subprocess, io
from PIL import Image

REPO = "/home/claude/skpalu/drowning-detection-dataset"
OUT = "/home/claude/dd/images"
os.makedirs(OUT, exist_ok=True)
sel = json.load(open("/home/claude/dd/selected.json"))
env = dict(os.environ, GIT_NO_LAZY_FETCH="1")
p = subprocess.Popen(["git", "cat-file", "--batch"], cwd=REPO, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
meta = []
for i, r in enumerate(sel):
    p.stdin.write((r["img_oid"] + "\n").encode()); p.stdin.flush()
    hdr = p.stdout.readline().decode().split()
    if hdr[1] == "missing":
        print("missing", r["name"]); continue
    data = p.stdout.read(int(hdr[2])); p.stdout.read(1)
    im = Image.open(io.BytesIO(data)).convert("RGB")
    W, H = im.size
    s = 1280 / max(W, H)
    if s < 1:
        im = im.resize((round(W * s), round(H * s)), Image.BILINEAR)
    im.save(f"{OUT}/{r['name']}.jpg", quality=90)
    meta.append({"name": r["name"], "split": r["split"], "orig_w": W, "orig_h": H, "w": im.size[0], "h": im.size[1], "labels": r["labels"]})
    if i % 500 == 0:
        print(i, flush=True)
p.stdin.close()
json.dump(meta, open("/home/claude/dd/meta.json", "w"))
print("saved", len(meta))
