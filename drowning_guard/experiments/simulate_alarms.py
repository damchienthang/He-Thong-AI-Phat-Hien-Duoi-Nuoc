"""TN1 / TN3: mo phong luat canh bao tren log video; dem bao dong gia moi gio tren video boi binh thuong."""
import glob, pickle, json, os
import numpy as np, joblib
from scipy.stats import chi2

B = joblib.load("/home/claude/drowning_guard/models/classifier.joblib")
TAU = B["tau"]
EXCLUDE = ("Drowning PSA", "submerged-young-woman", "woman-floating")  # co canh chim/duoi nuoc dan dung hoac khong ro: khong tinh vao bao dong gia


def probs(fr):
    if not len(fr["ids"]):
        return np.zeros((0, 3))
    return (B["rgb"].predict_proba(fr["rgb"]) + B["pose"].predict_proba(fr["pose"])) / 2


def simulate(frames, P, temporal, lost_rule, window=5.0, min_hits=3, lost_s=5.0, ratio=0.6, border=20, rearm=10.0):
    hist, last_box, last_t, last_alarm, lost_done, alarms = {}, {}, {}, {}, {}, []
    for fr, p in zip(frames, P):
        t = fr["t"]; seen = set()
        for tid, b, q in zip(fr["ids"], fr["boxes"], p[:, 2] if len(p) else []):
            seen.add(tid); hist.setdefault(tid, []).append((t, q)); last_box[tid] = b; last_t[tid] = t; lost_done[tid] = False
            rec = [x for (tt, x) in hist[tid] if tt > t - window]
            hit = (len(rec) >= min_hits and sum(x >= TAU for x in rec) >= min_hits and np.mean(rec) >= TAU) if temporal else q >= TAU
            if hit and t - last_alarm.get(tid, -1e9) >= rearm:
                last_alarm[tid] = t; alarms.append((t, tid, "behavior"))
        if lost_rule:
            for tid in list(last_t):
                if tid in seen or lost_done[tid] or t - last_t[tid] < lost_s:
                    continue
                lost_done[tid] = True
                x1, y1, x2, y2 = last_box[tid]
                edge = x1 < border or y1 < border or x2 > fr["W"] - border or y2 > fr["H"] - border
                before = [x for (tt, x) in hist[tid] if tt > last_t[tid] - window]
                if not edge and before and np.mean(before) >= TAU * ratio:
                    alarms.append((t, tid, "lost"))
    return alarms


def poisson_ci(k, T):
    lo = chi2.ppf(0.025, 2 * k) / 2 if k > 0 else 0.0
    hi = chi2.ppf(0.975, 2 * (k + 1)) / 2
    return lo / T, hi / T


rows, totals = [], {"A_frame": 0, "B_temporal": 0, "C_temporal_lost": 0}
hours = 0.0; psa = None
for path in sorted(glob.glob("/home/claude/dd/vidlogs/*.pkl")):
    d = pickle.load(open(path, "rb")); fr = d["frames"]
    if not fr:
        continue
    P = [probs(f) for f in fr]
    dur = fr[-1]["t"] + 1.0
    res = {k: simulate(fr, P, *cfg) for k, cfg in {"A_frame": (False, False), "B_temporal": (True, False), "C_temporal_lost": (True, True)}.items()}
    n_det = sum(len(f["ids"]) for f in fr)
    n_ids = len({i for f in fr for i in f["ids"]})
    frac_hi = float(np.mean(np.concatenate([p[:, 2] for p in P if len(p)]) >= TAU)) if n_det else 0.0
    name = d["name"].replace(".mp4", "")
    row = {"video": name, "giay": round(dur, 1), "anh": len(fr), "nguoi_phat_hien": n_det, "so_ID": n_ids,
           "ti_le_nguoi_vuot_nguong": round(frac_hi, 4), **{k: len(v) for k, v in res.items()}}
    if any(e in name for e in EXCLUDE):
        row["tinh_bao_dong_gia"] = False
        if "Drowning PSA" in name:
            psa = {k: [(round(t, 1), int(i), ty) for t, i, ty in v] for k, v in res.items()}
    else:
        row["tinh_bao_dong_gia"] = True; hours += dur / 3600
        for k in totals:
            totals[k] += len(res[k])
    rows.append(row)

far = {k: {"bao_dong": v, "gio": round(hours, 3), "lan_moi_gio": round(v / hours, 2),
           "CI95": [round(x, 2) for x in poisson_ci(v, hours)]} for k, v in totals.items()}
out = {"tau": round(TAU, 3), "videos": rows, "FAR": far, "PSA_alarms": psa}
json.dump(out, open("tn1_tn3_far.json", "w"), ensure_ascii=False, indent=1)
for r in rows:
    print(r)
print(json.dumps(far, indent=1)); print("PSA", psa)
