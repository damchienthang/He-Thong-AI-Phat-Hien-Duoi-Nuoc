"""DrowningGuard: phat hien nguoi -> theo doi -> hai luong dac trung -> gop -> canh bao theo thoi gian + luat mat dau."""
from collections import defaultdict, deque
from dataclasses import dataclass, field
import numpy as np
import joblib
from PIL import Image

from .features import crop_person, RGBEncoder, PoseEncoder

CLASSES = ["bơi", "đạp nước", "đuối nước"]


@dataclass
class Config:
    det_conf: float = 0.5          # nguong tin cay RF-DETR
    tau: float = 0.5               # nguong xac suat duoi nuoc (dat lai tu file mo hinh)
    window_s: float = 5.0          # cua so thoi gian xet canh bao
    min_hits: int = 3              # so lan vuot nguong toi thieu trong cua so
    lost_s: float = 5.0            # mat dau qua N giay thi xet luat mat dau
    lost_tau_ratio: float = 0.6    # nguoi mat dau phai co xac suat TB >= ratio*tau truoc khi mat
    border_px: int = 20            # mat dau sat mep anh thi coi la di ra khoi khung hinh
    rearm_s: float = 10.0          # sau 1 canh bao, cung 1 ID phai im lang N giay moi bao lai
    use_temporal: bool = True      # False = canh bao tung khung hinh (doi chung TN1)
    use_lost_rule: bool = True


@dataclass
class TrackState:
    hist: deque = field(default_factory=lambda: deque(maxlen=200))   # (t, p)
    last_box: tuple = None
    last_t: float = 0.0
    last_alarm_t: float = -1e9
    lost_alarm_done: bool = False


class DrowningGuard:
    def __init__(self, model_path, cfg: Config = None, detector="medium"):
        import supervision as sv
        bundle = joblib.load(model_path)
        self.clf_rgb, self.clf_pose = bundle["rgb"], bundle["pose"]
        self.cfg = cfg or Config()
        self.cfg.tau = bundle.get("tau", self.cfg.tau)
        from rfdetr import RFDETRMedium, RFDETRSmall, RFDETRNano
        self.det = {"medium": RFDETRMedium, "small": RFDETRSmall, "nano": RFDETRNano}[detector]()
        self.rgb, self.pose = RGBEncoder(), PoseEncoder()
        self.sv = sv
        self.reset()

    def reset(self, fps=1.0):
        from trackers import ByteTrackTracker
        self.tracker = ByteTrackTracker(lost_track_buffer=max(5, int(3 * fps)), frame_rate=fps,
                                        track_activation_threshold=0.5, minimum_consecutive_frames=1)
        self.tracks = defaultdict(TrackState)
        self.alarms = []

    def probs(self, img, boxes):
        crops = [crop_person(img, b) for b in boxes]
        whs = [(b[2] - b[0], b[3] - b[1]) for b in boxes]
        if not crops:
            return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3))
        pr = self.clf_rgb.predict_proba(self.rgb(crops))
        pp = self.clf_pose.predict_proba(self.pose(crops, whs))
        return pr, pp, (pr + pp) / 2  # gop muon (late fusion)

    def step(self, img: Image.Image, t: float):
        """Xu ly 1 khung hinh tai thoi diem t (giay). Tra ve danh sach nguoi va canh bao moi."""
        cfg = self.cfg
        d = self.det.predict(img, threshold=cfg.det_conf)
        d = d[d.class_id == 1] if len(d) else d  # lop nguoi (COCO)
        d = self.tracker.update(d)
        d = d[d.tracker_id >= 0] if len(d) else d
        boxes = d.xyxy.tolist() if len(d) else []
        ids = d.tracker_id.tolist() if len(d) else []
        _, _, pf = self.probs(img, boxes)
        new_alarms, people = [], []
        seen = set()
        for tid, b, p in zip(ids, boxes, pf):
            st = self.tracks[tid]; seen.add(tid)
            st.hist.append((t, float(p[2]))); st.last_box = tuple(b); st.last_t = t
            st.lost_alarm_done = False
            recent = [q for (tt, q) in st.hist if tt > t - cfg.window_s]
            if cfg.use_temporal:
                hit = len(recent) >= cfg.min_hits and sum(q >= cfg.tau for q in recent) >= cfg.min_hits and np.mean(recent) >= cfg.tau
            else:
                hit = p[2] >= cfg.tau
            if hit and t - st.last_alarm_t >= cfg.rearm_s:
                st.last_alarm_t = t
                a = {"t": t, "id": int(tid), "type": "hành vi", "p": float(np.mean(recent))}
                self.alarms.append(a); new_alarms.append(a)
            state = 2 if hit else (1 if p[2] >= cfg.tau * cfg.lost_tau_ratio else 0)
            people.append({"id": int(tid), "box": b, "p_drown": float(p[2]), "cls": int(np.argmax(p)), "state": state})
        if cfg.use_lost_rule:
            W, H = img.size
            for tid, st in self.tracks.items():
                if tid in seen or st.lost_alarm_done or st.last_box is None:
                    continue
                if t - st.last_t >= cfg.lost_s:
                    st.lost_alarm_done = True
                    x1, y1, x2, y2 = st.last_box
                    at_border = x1 < cfg.border_px or y1 < cfg.border_px or x2 > W - cfg.border_px or y2 > H - cfg.border_px
                    before = [q for (tt, q) in st.hist if tt > st.last_t - cfg.window_s]
                    if not at_border and before and np.mean(before) >= cfg.tau * cfg.lost_tau_ratio:
                        a = {"t": t, "id": int(tid), "type": "mất dấu", "p": float(np.mean(before))}
                        self.alarms.append(a); new_alarms.append(a)
        return people, new_alarms
