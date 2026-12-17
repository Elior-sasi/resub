"""Video -> cues: where the subtitles are, when each one starts and ends (every frame), what it says
(engines voting), how it looks (italic, colour, top/bottom)."""
import os, re, bisect, shutil, threading, time
import numpy as np, cv2
from . import words, vio, scan, ocr, vote, style, project, ckpt

DEFAULTS = {"lang": "auto", "paddle": True, "surya": True, "vote": True, "quality": "auto", "sens": 0.5,
            "min_frames": 6, "gpu": True, "picks": 5, "tesseract": False, "claude": False, "claude_all": False, "claude_key": "", "claude_model": "claude-sonnet-5-5",
            "colour_filter": True, "graphics": True, "lang_filter": True, "deep_check": True}


def _noop(*a, **k):
    pass


def vio_tc(f, fps):
    s = int(f / fps); r = round(fps) or 24
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}:{int(f) % r:02d}"


def engines_for(s, log=print):
    """The engines this run uses, in order. Paddle reads in-line; Surya in one batch at the end."""
    lang = s.get("lang", "auto")
    names = []
    if s.get("paddle", True) and ocr.can_read("paddle", lang):
        names.append("paddle")
    if s.get("tesseract", False) and ocr.can_read("tesseract", lang):
        names.append("tesseract")
    if s.get("surya", True):
        from . import surya
        if surya.ready():
            names.append("surya")
        elif not names:
            raise RuntimeError("השפה הזו נקראת רק ב-Surya, והוא עוד לא מותקן. התקן אותו בהעדפות (העדפות > מנועים).")
        elif lang == "he":
            log("Surya לא מותקן - העברית נקראת רק ב-Tesseract, והתוצאה תהיה חלשה יותר. מומלץ להתקין את Surya בהעדפות.")
    if not names:
        raise RuntimeError("אין מנוע OCR פעיל - בחר לפחות אחד בהעדפות")
    if not s.get("vote", True):
        names = names[:1]
    return names


# ------------------------------------------------------------------ pictures of a cue
def picks(g, n=5):
    """Frames to read: the fullest frame in the middle of the cue, plus up to four more spread over it."""
    fr = [(f, c) for f, c in g["cnt"] if g["a"] + 1 <= f <= g["b"] - 1] or g["cnt"]
    L = len(fr)
    mid = fr[int(L * 0.15):max(int(L * 0.15) + 1, int(L * 0.85))]
    top = max(c for _, c in mid)
    best = next(f for f, c in mid if c >= 0.97 * top)       # the earliest frame with (nearly) all of the text
    out = [best]
    if n > 1 and L >= 10:
        for q in ((0.3, 0.7) if n <= 3 else (0.2, 0.4, 0.6, 0.8)):
            f = fr[min(L - 1, int(L * q))][0]
            if all(abs(f - x) >= 2 for x in out):
                out.append(f)
    return out[:n]


def crop_box(g, reg, info):
    """The cue's area in the full-size frame."""
    s = g["scale"]; W, H = info["width"], info["height"]
    th = reg["text_h"] * H
    bx0, by0, bx1, by1 = g["band"]
    x0, y0, x1, y1 = g["box"]
    pad = 2.5 * th + g.get("xpad", 0)          # room at the sides: the faint ends of a line must not be cut
    X0 = int(max(0, (bx0 + x0) / s - pad)); X1 = int(min(W, (bx0 + x1 + 1) / s + pad))
    # top to bottom: the whole subtitle band - a piece of a cue where the scan saw one line still has two
    Y0 = int(max(0, min((by0 + y0) / s - 0.6 * th, by0 / s))); Y1 = int(min(H, max((by0 + y1 + 1) / s + 0.6 * th, by1 / s)))
    return X0, Y0, max(X0 + 8, X1), max(Y0 + 8, Y1)


def text_rows(mask, th):
    """Keep the pieces that sit on rows full of letters (a stray edge in the picture is alone on its row)."""
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return mask
    prof = cv2.GaussianBlur(mask.sum(axis=1).astype(np.float32).reshape(-1, 1), (1, 0), sigmaX=0, sigmaY=max(1.0, th / 6)).ravel()
    top = prof.max() or 1
    keep = np.zeros(n, bool)
    for i in range(1, n):
        cy = int(cen[i][1])
        keep[i] = prof[min(len(prof) - 1, max(0, cy))] >= 0.22 * top
    return keep[lab]


def clean_variant(crop, ink, th, boxes=None):
    """Black letters on white: what the engines read best when the picture behind is busy."""
    m = ink.mask(crop)
    if boxes:
        keep = np.zeros_like(m)
        for b in boxes:
            x0, y0, x1, y1 = b
            pad = int(0.25 * th)
            keep[max(0, int(y0) - pad):int(y1) + pad, max(0, int(x0) - pad):int(x1) + pad] = True
        m &= keep
    else:
        m = text_rows(m, th)
    img = np.full(m.shape, 255, np.uint8)
    img[m] = 0
    img = cv2.GaussianBlur(img, (0, 0), 0.6)
    img = cv2.copyMakeBorder(img, 12, 12, 16, 16, cv2.BORDER_CONSTANT, value=255)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), m


def strip_graphics(crop, ink, lines, cx=None, W=None):
    """Text in the picture that is not the subtitles - a sign or screen with dark letters on a light background,
    a number plate, a bus number - painted over before reading. A subtitle's letters are bright fill with a dark
    edge, so the subtitle ink covers ~10-16% of its box; dark print on a light background leaves almost none
    (its light background is one big area, not letters).
    -> (picture to read, pieces dropped, nothing but graphics)"""
    parts = [pt for ln in lines for pt in ln.get("parts", [ln])]
    if not parts:
        return crop, 0, False
    m = ink.mask(crop)
    v = scan.vmax(crop)
    cov, fill, light = [], [], []
    for pt in parts:
        x0, y0, x1, y1 = (int(round(q)) for q in pt["box"])
        x0, y0 = max(0, x0), max(0, y0)
        mm = m[y0:y1, x0:x1] if y1 > y0 and x1 > x0 else np.zeros((1, 1), bool)
        vv = v[y0:y1, x0:x1] if y1 > y0 and x1 > x0 else np.zeros((1, 1), np.uint8)
        cov.append(float(mm.mean()))
        fill.append(float(np.percentile(vv[mm], 75)) if mm.any() else 0.0)
        light.append(float((vv >= 200).mean()))
    top = max(cov)
    lim = max(0.06, 0.6 * top)
    # dark print on a light background (a screen, a sign): little subtitle ink AND mostly light around it.
    # Little ink alone is no proof - a subtitle on a pale wall with a thin outline has little ink too.
    # (a subtitle line over a bright floor still has ~0.09+ ink: "-Everything." at 00:38:33 had 0.091-0.103)
    dark_on_light = [c < min(lim, 0.08) and lt >= 0.45 for c, lt in zip(cov, light)]
    if all(dark_on_light):
        return crop, len(parts), True
    inked = [f for f, c in zip(fill, cov) if c >= lim and f > 0]
    tf = max(inked) if inked else 0
    # a logo next to a subtitle ("DOLBY SR" over "That silence"): its letters greyer than the subtitle's white
    drop = [pt for pt, d_, f, c in zip(parts, dark_on_light, fill, cov) if d_ or (tf and 0 < f and (f < tf - 30 and c < lim or f < tf - 60))]
    if cx is not None and W:
        # credits and signs are laid out side by side ("Wardrobe ...      Make-up ..."); a subtitle line is one
        # piece across the middle of the picture. A row of pieces far apart with none across the middle: layout.
        th = ink.th
        for ln in lines:
            ps = sorted([pt for pt in ln.get("parts", [ln]) if not any(pt is d_ for d_ in drop)], key=lambda q: q["box"][0])
            gaps = [b["box"][0] - a["box"][2] for a, b in zip(ps, ps[1:])]
            if gaps and max(gaps) > 3 * th:
                mid = [q for q in ps if q["box"][0] <= cx + 0.03 * W and q["box"][2] >= cx - 0.03 * W]
                if not mid:
                    return crop, len(parts), True       # a credits card / sign board, not a subtitle
                drop += [q for q in ps if q not in mid]
        # small text off to the side of a subtitle (a bus number, a shop sign): smaller than the subtitle's
        # lines and not across the middle
        kept = [q for q in parts if not any(q is d_ for d_ in drop)]
        midp = [q for q in kept if q["box"][0] <= cx + 0.05 * W and q["box"][2] >= cx - 0.05 * W]
        if midp:
            hmid = float(np.median([q["box"][3] - q["box"][1] for q in midp]))
            drop += [q for q in kept if q not in midp and (q["box"][3] - q["box"][1]) < 0.8 * hmid]
        # nothing across the middle at all: a credit or sign at the side ("Casting Esther Kling" bottom left);
        # or every line centred well off the middle ("Director of Photography Itzik Portal" from the left edge)
        kept = [q for q in parts if not any(q is d_ for d_ in drop)]
        if kept and not any(q["box"][0] <= cx + 0.05 * W and q["box"][2] >= cx - 0.05 * W for q in kept):
            return crop, len(parts), True
        rows = [[q for q in ln.get("parts", [ln]) if any(q is k_ for k_ in kept)] for ln in lines]
        cen = [(min(q["box"][0] for q in r) + max(q["box"][2] for q in r)) / 2 - cx for r in rows if r]
        if cen and all(abs(c_) > 0.12 * W for c_ in cen) and (all(c_ > 0 for c_ in cen) or all(c_ < 0 for c_ in cen)):
            return crop, len(parts), True
    if not drop:
        return crop, 0, False
    if len(drop) >= len(parts):
        return crop, len(parts), True
    out = crop.copy()
    keepm = np.zeros(crop.shape[:2], bool)                 # never paint over the letters that stay
    for q in parts:
        if not any(q is d_ for d_ in drop):
            x0, y0, x1, y1 = (int(round(t)) for t in q["box"])
            keepm[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = True
    for pt in drop:
        x0, y0, x1, y1 = (int(round(v)) for v in pt["box"])
        x0, y0 = max(0, x0 - 3), max(0, y0 - 3); x1, y1 = min(crop.shape[1], x1 + 3), min(crop.shape[0], y1 + 3)
        if x1 <= x0 or y1 <= y0:
            continue
        ring = np.concatenate([crop[y0, x0:x1], crop[y1 - 1, x0:x1], crop[y0:y1, x0], crop[y0:y1, x1 - 1]])
        sub = out[y0:y1, x0:x1]
        sub[~keepm[y0:y1, x0:x1]] = np.median(ring, axis=0).astype(np.uint8)
    return out, len(drop), False


def save_mask(d, i, m, g):
    """The letters found, cut like the review picture - the print-check lays readings over it."""
    tx0, ty0, tx1, ty1 = g.get("tight") or (0, 0, m.shape[1], m.shape[0])
    out = np.zeros((ty1 - ty0, tx1 - tx0), np.uint8)          # same size as the review picture, even where
    sy0, sx0 = max(0, ty0), max(0, tx0)                        # the picture reaches past the reading crop
    sy1, sx1 = min(m.shape[0], ty1), min(m.shape[1], tx1)
    if sy1 > sy0 and sx1 > sx0:
        out[sy0 - ty0:sy1 - ty0, sx0 - tx0:sx1 - tx0] = m[sy0:sy1, sx0:sx1].astype(np.uint8) * 255
    cv2.imwrite(os.path.join(d, "crops", f"m{i}.png"), out)


def upscaled(crop):
    """Twice the size, sharp: small letters (720p, signs) read better."""
    up = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    return cv2.addWeighted(up, 1.5, cv2.GaussianBlur(up, (0, 0), 1.2), -0.5, 0)


def half(lines):
    """Boxes read on the doubled picture, back in the crop's pixels."""
    for ln in lines:
        ln["box"] = [v / 2 for v in ln["box"]]
    return lines


# ------------------------------------------------------------------ live view
class Live:
    """What the app shows while a run goes: the counters, the frame being worked on (with the subtitle
    area and the letters found painted on it, ~2 times a second) and every cue the moment it is read.
    The app passes a dict; without one (CLI, tests) nothing is drawn."""

    def __init__(self, box, video, info, regs, sens):
        self.box, self.video, self.info, self.regs = box, video, info, regs
        self.sens = sens
        self.t_img = 0.0
        self.snap = None
        self.stop = threading.Event()
        self.th = None
        if box is not None:
            box.update(phase="", frame=0, total=0, found=0, fps=0.0, v=0, img=None, cues=[], done=0, n=0, deep_finds=[], deep_n=0)

    def set(self, **kw):
        if self.box is not None:
            self.box.update(**kw)

    def _paint(self, fr, boxes=(), masks=(), snap=None):
        """Frame at 960 wide: subtitle areas framed, in cyan exactly the letters the program counts (the
        scan's own masks, not a new guess), the cue being read in white."""
        H, W = fr.shape[:2]
        s = min(1.0, 960 / W)
        img = cv2.resize(fr, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA) if s < 1 else fr.copy()
        h, w = img.shape[:2]

        def paint(mask, x, y, sx, sy):
            if mask is None or not mask.any():
                return
            mw, mh = max(1, int(round(mask.shape[1] * sx))), max(1, int(round(mask.shape[0] * sy)))
            mm = cv2.resize(mask.astype(np.uint8), (mw, mh), interpolation=cv2.INTER_NEAREST).astype(bool)
            x, y = int(round(x)), int(round(y))
            mm = mm[:max(0, h - y), :max(0, w - x)]
            img[y:y + mm.shape[0], x:x + mm.shape[1]][mm] = (255, 220, 0)
        if snap:
            ps = w / snap["w"]
            for x0, y0, x1, y1, m in snap["bands"]:
                paint(m, x0 * ps, y0 * ps, ps, ps)
        for X0, Y0, m in masks:
            paint(m, X0 * s, Y0 * s, s, s)
        for r in self.regs:
            x0, y0, x1, y1 = int(r["x0"] * w), int(r["y0"] * h), int(r["x1"] * w), int(r["y1"] * h)
            cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), (102, 209, 255) if r["pos"] == "bottom" else (255, 197, 142), 2)
        for b in boxes:
            cv2.rectangle(img, (int(b[0] * s), int(b[1] * s)), (int(b[2] * s), int(b[3] * s)), (255, 255, 255), 2)
        return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()

    def frame(self, fr, boxes=(), force=False, masks=()):
        """A frame we already have (sampling and reading stages)."""
        if self.box is None or (time.time() - self.t_img < 0.5 and not force):
            return
        self.t_img = time.time()
        self.box["img"] = self._paint(fr, boxes, masks); self.box["v"] += 1

    def start_scan_preview(self):
        """While the scan runs (bands only, small), a side thread shows the whole current frame."""
        if self.box is None:
            return

        def go():
            last = -1
            while not self.stop.wait(0.5):
                f = self.box.get("frame", 0)
                if f == last:
                    continue
                last = f
                try:
                    fr = vio.grab(self.video, f, self.info)
                    if fr is not None and not self.stop.is_set():
                        self.box["img"] = self._paint(fr, snap=self.snap); self.box["v"] += 1
                except Exception:
                    pass
        self.stop.clear()
        self.th = threading.Thread(target=go, daemon=True); self.th.start()

    def stop_preview(self):
        self.stop.set()

    def cue(self, item, fps):
        if self.box is None or item is None:
            return
        c = {k: v for k, v in item.items() if k != "raw"}
        c.update(id=100000 + item["seg"], start=round(item["a"] / fps, 3), end=round((item["b"] + 1) / fps, 3),
                 review=item["conf"] < 0.8, checked=False, live=True)
        self.box["cues"].append(c)

    def show(self, cues):
        """A run that goes on after a stop: the cues made before it are shown again (they were read in the
        stopped run - with none sent the list said "no cues yet" until the end)."""
        if self.box is None:
            return
        fps = self.info["fps_num"] / self.info["fps_den"]
        self.box["cues"] = [dict({k: v for k, v in c.items() if k not in ("cands", "raw")}, live=True,
                                 seg=(c.get("segs") or [c["id"]])[0],
                                 start=round(c["a"] / fps, 3), end=round((c["b"] + 1) / fps, 3))
                            for c in cues if not c.get("deleted")]


# ------------------------------------------------------------------ run
def run(d, s, log=print, prog=_noop, stage=_noop, live=None, resume=True):
    """The whole job for project folder d with settings s. resume: start from where a stopped run of the same video
    with the same settings got to (rs/ckpt.py); False starts over."""
    s = dict(DEFAULTS, **{k: v for k, v in (s or {}).items() if v is not None})
    p = project.load(d)
    video, info = p["video"], p["info"]
    if not os.path.exists(video):
        raise RuntimeError("קובץ הווידאו לא נמצא: " + video)
    names = engines_for(s, log)
    lang = s["lang"]
    fast = [n for n in names if n != "surya"]
    det = ocr.engine("paddle", lang if ocr.can_read("paddle", lang) else "auto", s["quality"], s["gpu"])
    eng = {n: ocr.engine(n, lang, s["quality"], s["gpu"]) for n in names}
    if "paddle" in eng:
        log("PaddleOCR רץ על " + ("כרטיס המסך" if eng["paddle"].gpu else "המעבד")
            + (", מודל גדול" if eng["paddle"].quality == "medium" else ", מודל רגיל"))
    N = p.get("n_frames") or vio.count_frames(video) or int(info["duration"] * info["fps"])
    rng = p.get("range")
    if rng:
        rng = [max(0, int(rng[0])), min(N - 1, int(rng[1]))]
        if rng[1] <= rng[0]:
            rng = None
    t0 = time.time()
    K = ckpt.key(p, s)
    RS = ckpt.load(d, K) if resume else None
    if not resume:
        ckpt.clear(d)
    ORDER = ("scan", "read", "read_done", "deep", "deep_done", "claude")
    at = ORDER.index(RS["step"]) if RS else -1
    SD = RS["data"] if RS else {}
    if RS:
        log("ממשיך את הריצה שנעצרה " + ckpt.STEPS[RS["step"]])

    stage("מאתר את אזור הכתוביות", 0.0, 0.03)
    L = Live(live, video, info, [], s["sens"])
    regs = SD.get("regs") or p.get("regions")
    if at >= 0:
        pass
    elif not regs or all(r.get("auto") for r in regs) and not p.get("regions_locked"):
        def sample(k, n, fr, boxes):
            L.set(phase="regions", done=k + 1, total=n)
            L.frame(fr, boxes, force=True)
        regs = scan.regions(video, info, det, log=log, prog=prog, any_text=not ocr.can_read("paddle", lang), rng=rng,
                            N=N, on_sample=sample)
        p["regions"] = regs; project.save(d, p)
    else:
        log("משתמש באזורים שסימנת")
    R = {r["id"]: r for r in regs}

    L.regs = regs
    fps = info["fps_num"] / info["fps_den"]
    A0 = rng[0] if rng else 0
    total = (rng[1] - rng[0] + 1) if rng else N
    t_scan = time.time()

    def tick(f, found, snap=None):
        L.snap = snap
        el = max(0.001, time.time() - t_scan)
        L.set(frame=f, found=found, fps=round((f - A0) / el, 1), done=f - A0)

    stage("סורק כל פריים", 0.03, 0.36 if s.get("deep_check", True) else 0.42)
    L.set(phase="scan", total=total, frame=A0, done=0)
    L.start_scan_preview()
    if rng:
        fps = info["fps_num"] / info["fps_den"]
        log(f"רק הטווח שסימנת: {vio_tc(rng[0], fps)} עד {vio_tc(rng[1], fps)}")
    if at >= 0:                                   # scanned before the stop
        L.stop_preview()
        segs, end = SD.get("segs"), SD["end"]
    else:
        try:
            segs, end = scan.scan(video, info, regs, {"sens": s["sens"], "min_frames": s["min_frames"],
                                                      "colour": s.get("colour_filter", True)}, prog=prog,
                                  n_frames=N, rng=rng, tick=tick)
        finally:
            L.stop_preview()
        ckpt.save(d, K, "scan", regs=regs, segs=segs, end=end)
    nf = end - (rng[0] if rng else 0)
    if at < 0:
        log(f"נסרקו {nf} פריימים, נמצאו {len(segs)} קטעים עם טקסט ({round(time.time() - t0)} שניות)")

    if at < 2:
        stage("קורא את הטקסט", 0.36, 0.76) if s.get("deep_check", True) else stage("קורא את הטקסט", 0.42, 0.97)
        L.set(phase="read", n=len(segs), done=0, found=len(segs))
        if at < 1:
            shutil.rmtree(os.path.join(d, "crops"), ignore_errors=True)
        os.makedirs(os.path.join(d, "crops"), exist_ok=True)
        sdir = os.path.join(d, "surya_in")
        if at < 1:                                # resumed: pictures of cues not finished yet wait here for Surya
            shutil.rmtree(sdir, ignore_errors=True)
        if "surya" in names:
            os.makedirs(sdir, exist_ok=True)
        need = {}
        for i, g in enumerate(segs):
            if at < 1:
                g["picks"] = picks(g, s["picks"] if s["vote"] else 1)
                g["cands"] = []; g["svar"] = []; g["left"] = len(g["picks"])
            for k, f in enumerate(g["picks"]):
                need.setdefault(f, []).append((i, k))
        R_ = R
        queue = []                                    # cues waiting for Surya (it reads in batches)
        n_done = [int(SD.get("n_done", 0))] if at == 1 else [0]
        # (cue, pick) pairs read - a frame can hold pieces of two cues; resuming goes by pair
        done_pairs = set(SD.get("done") or ()) if at == 1 else set()
        n_pairs = sum(len(v) for v in need.values())
        save_read = ckpt.Every(lambda: ckpt.save(d, K, "read", regs=regs, segs=segs, end=end, done=done_pairs,
                                                 n_done=n_done[0], pct=round(len(done_pairs) / max(1, n_pairs), 3)))

        def finished(i):
            """A cue is read by every engine: show it now."""
            n_done[0] += 1
            L.set(done=n_done[0])
            L.cue(_item(i, segs[i], R_), fps)

        def flush_surya(force=False):
            imgs = sum(len(segs[i]["svar"]) for i in queue)
            if not queue or (imgs < 72 and not force):
                return
            jobs = [(i, p_, k, v) for i in queue for p_, k, v in segs[i]["svar"]]
            res = eng["surya"].read_paths([j[1] for j in jobs])
            for (i, p_, k, v), lines in zip(jobs, res):
                segs[i]["cands"].append({"engine": "surya", "variant": v, "k": k, "lines": lines})
                try:
                    os.remove(p_)
                except OSError:
                    pass
            for i in queue:
                finished(i)
            queue.clear()
        inks = {}
        W, H = info["width"], info["height"]
        if at == 1:                                   # what was read before the stop shows again
            for i, g in enumerate(segs):
                if g.get("left") == 0:
                    L.cue(_item(i, g, R_), fps)
                elif any(not os.path.exists(p_) for p_, _k, _v in g.get("svar", ())):
                    # its pictures for Surya are gone (read and deleted after the save): read the cue again
                    g["cands"] = []; g["svar"] = []; g["left"] = len(g["picks"]); g.pop("easy", None)
                    done_pairs.difference_update((i, k) for k in range(len(g["picks"])))
            L.set(done=n_done[0])
            log(f"ממשיך לקרוא: {n_done[0]} מתוך {len(segs)} קטעים נקראו לפני העצירה")
        todo_f = sorted(f for f, v in need.items() if any(ik not in done_pairs for ik in v))
        done = len(need) - len(todo_f)
        for f, fr in vio.frames_at(video, W, H, [(f, f) for f in todo_f], fps=info["fps_num"] / info["fps_den"],
                                   times=project.frame_times(d)):
            for i, k in need.get(f, []):
                if (i, k) in done_pairs:
                    continue
                done_pairs.add((i, k))
                g = segs[i]; reg = R[g["r"]]
                if g.get("easy") and k != 0:             # its first frames all read the same: enough (but the
                                                         # review picture comes from frame k=0)
                    g["left"] -= 1
                    if g["left"] == 0:
                        finished(i)
                    continue
                th = reg["text_h"] * H
                if g["r"] not in inks:
                    inks[g["r"]] = scan.Ink(th, reg.get("v_fill", 235), s["sens"], wide=False,
                                            hues=reg.get("hues", []) if s.get("colour_filter", True) else None)
                X0, Y0, X1, Y1 = crop_box(g, reg, info)
                crop = np.ascontiguousarray(fr[Y0:Y1, X0:X1])
                L.set(frame=f)
                m = None
                boxes = None
                first = {}
                only = False
                rd = "paddle" if "paddle" in fast else None
                first_lines = eng[rd].read(crop) if rd else det.read(crop)
                # text running into the side of the picture: the line is longer than the scan saw - widen and
                # read this cue again from here on (what was read cut short is dropped)
                touch = any((ln["box"][0] <= 2 and X0 > 0) or (ln["box"][2] >= crop.shape[1] - 3 and X1 < W)
                            for ln in first_lines)
                if touch and not g.get("xpad"):
                    g["xpad"] = int(max(3 * th, 0.12 * W))
                    X0, Y0, X1, Y1 = crop_box(g, reg, info)
                    crop = np.ascontiguousarray(fr[Y0:Y1, X0:X1])
                    first_lines = eng[rd].read(crop) if rd else det.read(crop)
                    g["cands"] = []; g["svar"] = []; g["redo_pic"] = True
                # the band was read whole (a line the scan missed still counts); the readers get the rows with text
                # in them - a tall picture with the text small in it reads worse (Surya most of all)
                missed = False
                if first_lines:
                    py0 = min(ln["box"][1] for ln in first_lines); py1 = max(ln["box"][3] for ln in first_lines)
                    # a line Paddle did not find (a "-Everything." over a bright floor) still has subtitle ink:
                    # rows of ink next to the found lines are kept in the picture, and it is read again
                    ink_rows = inks[g["r"]].mask(crop).sum(axis=1) >= max(3, 0.05 * th)
                    runs, r0 = [], None
                    for yy, on in enumerate(list(ink_rows) + [False]):
                        if on and r0 is None:
                            r0 = yy
                        elif not on and r0 is not None:
                            if yy - r0 >= 0.3 * th:
                                runs.append((r0, yy))
                            r0 = None
                    for a_, b_ in runs:
                        if b_ <= py0 and py0 - b_ <= 1.2 * th and a_ < py0 - 0.2 * th:
                            py0 = a_; missed = True
                    for a_, b_ in runs:
                        if a_ >= py1 and a_ - py1 <= 1.2 * th and b_ > py1 + 0.2 * th:
                            py1 = b_; missed = True
                    ty0 = int(max(0, py0 - 0.6 * th))
                    ty1 = int(min(crop.shape[0], py1 + 0.6 * th))
                    if ty1 - ty0 >= 8 and (ty0 > 0 or ty1 < crop.shape[0]):
                        crop = np.ascontiguousarray(crop[ty0:ty1]); Y0 += ty0; Y1 = Y0 + crop.shape[0]
                        sh = lambda q: dict(q, box=[q["box"][0], q["box"][1] - ty0, q["box"][2], q["box"][3] - ty0])
                        first_lines = [dict(sh(ln), **({"parts": [sh(q) for q in ln["parts"]]} if "parts" in ln else {}))
                                       for ln in first_lines]
                if missed:                               # read the tighter picture again: the line may show now
                    first_lines = eng[rd].read(crop) if rd else det.read(crop)
                    g["missed"] = True                   # and no early stop for this cue
                if rd:
                    first[rd] = first_lines
                if s.get("graphics", True):            # signs, screens and plates in the picture: painted over
                    clean_crop, ndrop, only = strip_graphics(crop, inks[g["r"]], first_lines, cx=W / 2 - X0, W=W)
                    if only:
                        g["graphic"] = g.get("graphic", 0) + 1
                        g.setdefault("gtext", _text(first_lines))
                        fast_k = []
                    else:
                        fast_k = fast
                    if ndrop and not only:
                        crop = clean_crop; first = {}
                else:
                    fast_k = fast
                for n in fast_k:
                    lines = first.get(n) or eng[n].read(crop)
                    g["cands"].append({"engine": n, "variant": "o", "k": k, "lines": lines})
                    if n == "paddle":                  # Paddle's boxes are tight; Tesseract's take in picture edges
                        boxes = boxes or [ln["box"] for ln in lines]
                pic = k == 0 or g.pop("redo_pic", False)  # the review picture, its letters, slant and colour
                if pic:
                    if boxes:                          # the picture for review: just the text, with some room
                        m_ = 0.6 * th
                        tx0 = int(max(0, X0 + min(b[0] for b in boxes) - m_)); tx1 = int(min(W, X0 + max(b[2] for b in boxes) + m_))
                        ty0 = int(max(0, Y0 + min(b[1] for b in boxes) - m_ * 0.6)); ty1 = int(min(H, Y0 + max(b[3] for b in boxes) + m_ * 0.6))
                        g["crop"] = [tx0, ty0, tx1, ty1]
                    else:
                        g["crop"] = [X0, Y0, X1, Y1]
                    a_, b_, c_, d_ = g["crop"]
                    cv2.imwrite(os.path.join(d, "crops", f"s{i}.jpg"), fr[b_:d_, a_:c_], [cv2.IMWRITE_JPEG_QUALITY, 92])
                    g["tight"] = (a_ - X0, b_ - Y0, c_ - X0, d_ - Y0)
                if only:
                    pass                               # only signs/screens in this frame: nothing to read
                elif s["vote"] or not fast:
                    cv_img, m = clean_variant(crop, inks[g["r"]], th, boxes)
                    up = upscaled(crop)
                    for n in fast:
                        g["cands"].append({"engine": n, "variant": "c", "k": k, "lines": eng[n].read(cv_img)})
                        g["cands"].append({"engine": n, "variant": "u", "k": k, "lines": half(eng[n].read(up))})
                    if pic:
                        g["shear"] = style.italic(m)
                        g["color"] = style.colour(crop, m)
                        save_mask(d, i, m, g)
                    if "surya" in names:
                        po, pc, pu = (os.path.join(sdir, f"{i}_{k}_{v}.png") for v in "ocu")
                        cv2.imwrite(po, crop); cv2.imwrite(pc, cv_img); cv2.imwrite(pu, up)
                        g["svar"] += [(po, k, "o"), (pc, k, "c"), (pu, k, "u")]
                if pic and m is None:
                    _, m = clean_variant(crop, inks[g["r"]], th, boxes)
                    g["shear"] = style.italic(m); g["color"] = style.colour(crop, m)
                    save_mask(d, i, m, g)
                L.frame(fr, [(X0, Y0, X1, Y1)], masks=[(X0, Y0, m)] if m is not None else ())
                if "surya" not in names and not g.get("easy") and not g.get("missed"):
                    rd_ = [c_ for c_ in g["cands"] if c_["engine"] == "paddle" and c_["variant"] in ("o", "u")]
                    ks = {c_["k"] for c_ in rd_}
                    if len(ks) >= 2 and len({_text(c_["lines"]) for c_ in rd_}) == 1 and \
                            all(ln.get("conf", 1) >= 0.95 for c_ in rd_ for ln in c_["lines"]) and _text(rd_[0]["lines"]).strip():
                        g["easy"] = True
                g["left"] -= 1
                if g["left"] == 0:
                    if "surya" in names:
                        queue.append(i)
                    else:
                        finished(i)
            if "surya" in names:
                flush_surya()
            if not queue:                             # nothing waiting for Surya: a safe place to resume from
                save_read()
            done += 1
            prog(done / max(1, len(need)))
        if "surya" in names:
            flush_surya(force=True)
            shutil.rmtree(sdir, ignore_errors=True)
        ckpt.save(d, K, "read_done", regs=regs, segs=segs, end=end)

    stage("מאחד ובודק", 0.76 if s.get("deep_check", True) else 0.97, 0.77 if s.get("deep_check", True) else 0.98)
    if at >= 3:                                  # the cues were made before the stop
        cues, removed = SD["cues"], SD["removed"]
    else:
        removed = []
        cues = build(segs, regs, info, lang, d, s, removed)
    if at >= 2:                                  # read before the stop: show them now, not at the end
        L.show(cues)
    if at < 3:
        try:                                     # print-check: the subtitles' own typeface decides close calls
            from . import render
            st = render.calibrate(d, cues, info, log=log)
            if st:
                p = project.load(d); p["style"] = st; project.save(d, p)
                render.refine(d, cues, st, log=log)
        except Exception as e:
            log(f"בדיקת הדפסה דולגה: {e}")
    if at >= 4:                                  # the deep check was done before the stop
        missed_spans = SD.get("missed") or []
    else:
        missed_spans = []
        if s.get("deep_check", True):
            stage("בדיקה עמוקה: מחפש כתוביות שפוספסו", 0.77, 0.98)
            L.set(phase="deep", done=0, n=0)
            from . import missed
            dsave = ckpt.Every(lambda st_: ckpt.save(d, K, "deep", regs=regs, end=end, cues=cues, removed=removed,
                                                     dstate=st_, pct=st_.get("pct")))
            try:
                ink_for = lambda r, th: scan.Ink(th, r.get("v_fill", 235), s["sens"], wide=False,
                                                hues=r.get("hues", []) if s.get("colour_filter", True) else None)
                def dprog(x, i=0, n_=0):
                    prog(x); L.set(done=i, n=n_)
                missed_spans = missed.check(video, info, regs, cues, d, det,
                                            strip=strip_graphics if s.get("graphics", True) else None,
                                            inks=ink_for, lang=lang, log=log, prog=dprog, rng=rng, n=N, show=L,
                                            state=SD.get("dstate") if at == 3 else None, save=dsave)
            except Exception as e:
                if type(e).__name__ == "Cancelled":  # the user stopped the run: stop (it can go on later)
                    raise
                log("הבדיקה העמוקה דולגה: " + str(e))
            # what the deep check sorted out goes into the cues (marked for review): missed cues added, short ones lengthened
            apply_deep(cues, missed_spans, int(s.get("min_frames", 6)), _main_colour(cues))
            missed_spans = [m_ for m_ in missed_spans if m_["why"] not in ("add", "time")]
            tm_ = project.timing(d)
            for c_ in cues:
                c_["start"], c_["end"] = tm_(c_["a"], c_["b"])
            for m_ in missed_spans:
                m_["start"], m_["end"] = tm_(m_["a"], m_["b"])
        tidy(cues, removed, log, info["fps_num"] / info["fps_den"])
        tm_ = project.timing(d)
        for c_ in cues:
            c_["start"], c_["end"] = tm_(c_["a"], c_["b"])
        ckpt.save(d, K, "deep_done", regs=regs, end=end, cues=cues, removed=removed, missed=missed_spans)
    claude_err = None
    if s.get("claude") and s.get("claude_key"):
        stage("Claude בודק" + (" את כל הכתוביות" if s.get("claude_all") else " את מה שסומן לבדיקה"), 0.98, 1.0)
        allc = bool(s.get("claude_all"))
        from . import claude
        csave = ckpt.Every(lambda: ckpt.save(d, K, "claude", regs=regs, end=end, cues=cues, removed=removed,
                                             missed=missed_spans))
        try:
            # after a stop, the cues Claude already answered are not sent again ('_cl')
            ids = [c["id"] for c in cues if not c.get("_cl")] if allc else None
            nC = len(ids) if allc else sum(1 for c in cues if c["review"] and not c.get("checked") and not c.get("_cl"))
            L.set(phase="claude", done=0, n=nC, all=allc)
            def cprog(x):
                prog(x); L.set(done=int(round(x * nC)))
            claude.check(d, cues, s, log=log, prog=cprog, only=ids, save=csave)
        except Exception as e:                         # the cues are ready - Claude's step only adds to them
            if type(e).__name__ == "Cancelled":
                raise
            log("בדיקת Claude דולגה: " + str(e))
            claude_err = str(e)
    for c_ in cues:
        c_.pop("_cl", None)
    for r_ in removed:
        r_["start"], r_["end"] = project.timing(d)(r_["a"], r_["b"])
    data = {"cues": cues, "made": time.time(), "settings": s, "engines": names, "frames": nf, "removed": removed,
            "claude_error": claude_err, "missed": missed_spans}
    project.save_cues(d, data)
    ckpt.clear(d)                                # finished: nothing to resume
    rv = sum(1 for c in cues if c["review"])
    log(f"{len(cues)} כתוביות" + (f", {rv} מסומנות לבדיקה" if rv else "") + f" ({round(time.time() - t0)} שניות)")
    prog(1.0)
    return data


def tidy(cues, removed, log=print, fps=25.0):
    """Last sorting before Claude:
    - a cue lying inside another (same place on screen, its frames within the other's) whose words are all in
      the other is a piece of it ("You're gonna wake" inside "You're gonna wake up my brain!" at 01:12:52, a
      reading of half the picture, left over when the deep check lengthened the whole cue): out, into 'removed';
    - a cue in another colour than most of the film's subtitles (the gold of a company logo at the end) is
      marked for review ('odd_colour') - only marked, coloured lines can be real subtitles (songs, signs read out)."""
    live = [c for c in cues if not c.get("deleted")]
    gone = set()
    # rolling credits: text moving up the screen is read as a crowd of short garbled "cues" - 156 of them in the
    # last 3 minutes of Passover Fever (Hebrew credits read as "un7x 7DユN", "ハウT NDN"). A cue is garbled when it
    # has Greek/kana/CJK letters, few real words (< half) or a low agreement (< 0.7). Where, within 15 s either
    # side, 10+ cues stand and 70%+ of them are garbled, they are credits - the real lines among them too (the
    # title card, "Subtitles: ...") - and garbled cues right after (each within 30 s of the last) as well. Out,
    # into 'removed' (restorable from the report). Bonjour Monsieur Shlomi: none.
    odd = re.compile(r"[\u0370-\u03ff\u3040-\u30ff\u4e00-\u9fff]")

    def garbled(c):
        r = words.ratio(c["text"])
        return bool(odd.search(c["text"])) or r is None or r < 0.5 or c.get("conf", 1.0) < 0.7
    W = int(15 * fps)
    for pos in {c.get("pos", "bottom") for c in live}:
        row = sorted([c for c in live if c.get("pos", "bottom") == pos], key=lambda c: c["a"])
        A = [c["a"] for c in row]; bad = [garbled(c) for c in row]
        last = None
        for i, c in enumerate(row):
            lo, hi = bisect.bisect_left(A, c["a"] - W), bisect.bisect_right(A, c["a"] + W)
            if hi - lo >= 10 and sum(bad[lo:hi]) >= 0.7 * (hi - lo):
                gone.add(id(c)); last = c["b"]
            elif last is not None and bad[i] and c["a"] - last <= 2 * W:
                gone.add(id(c)); last = c["b"]
    if gone:
        removed += [_gone(c, "credits") for c in live if id(c) in gone]
        cues[:] = [c for c in cues if id(c) not in gone]
        log(f"{len(gone)} קטעים של כתוביות סיום / פתיחה נגללות הוסרו")
        live = [c for c in cues if not c.get("deleted")]
        gone = set()
    # the same subtitle cut in two: the same text, the same place, <= 3 frames apart (after the deep check read the
    # gap and lengthened the first up to the second) - one cue. "Which one, Abir or Adir?" at 00:44:15 of Bonjour
    # Monsieur Shlomi went off for 11 frames over a white shirt and came back as a second cue (2026-12-16).
    for pos in {c.get("pos", "bottom") for c in live}:
        row = sorted([c for c in live if c.get("pos", "bottom") == pos], key=lambda c: c["a"])
        cur = None
        for c in row:
            if cur is not None and c["a"] - cur["b"] - 1 <= 3 and vote.key(c["text"]) and \
                    vote.sim(vote.key(c["text"]), vote.key(cur["text"])) >= 0.92:
                cur["b"] = max(cur["b"], c["b"])
                cur["segs"] = list(cur.get("segs") or []) + [x for x in (c.get("segs") or []) if x not in (cur.get("segs") or [])]
                if c.get("review") and not cur.get("review"):
                    cur["review"] = True
                gone.add(id(c)); continue
            cur = c
    if gone:
        removed += [_gone(c, "joined") for c in live if id(c) in gone]
        cues[:] = [c for c in cues if id(c) not in gone]
        log(f"{len(gone)} כתוביות שנחתכו לשתיים אוחדו")
        live = [c for c in cues if not c.get("deleted")]
        gone = set()
    for c in live:
        kc = vote.key(c["text"])
        if not kc:
            continue
        for o in live:
            if o is c or id(o) in gone or o.get("pos", "bottom") != c.get("pos", "bottom"):
                continue
            ko = vote.key(o["text"])
            if (o["a"] - 1 <= c["a"] and c["b"] <= o["b"] + 1 and len(ko) > len(kc) and kc in ko):
                gone.add(id(c)); break
    if gone:
        removed += [_gone(c, "inner") for c in live if id(c) in gone]
        cues[:] = [c for c in cues if id(c) not in gone]
        log(f"{len(gone)} כתוביות שהן חלק מכתובית אחרת הוסרו")
    main = _main_colour(cues)
    n = 0
    if main:
        for c in cues:
            if c.get("color") and not style.near(c["color"], main) and not c.get("deleted"):
                c["review"] = True; c["odd_colour"] = True; n += 1
    if n:
        log(f"{n} כתוביות בצבע אחר מרוב הכתוביות סומנו לבדיקה")


def apply_deep(cues, spans, min_frames=6, main_colour=None):
    """Deep-check results into the cues: 'time' moves a cue's edges out (fix_a/fix_b), 'add' makes a new cue
    from the text read there. Both are marked for review (deep: 'time' / 'add') so they are looked at."""
    by = {c["id"]: c for c in cues}
    nid = max([c["id"] for c in cues] or [0])
    for m in spans:
        if m["why"] == "time" and m.get("cue") in by:
            c = by[m["cue"]]
            c["a"], c["b"] = min(c["a"], m["fix_a"]), max(c["b"], m["fix_b"])
            c["review"] = True; c["deep"] = "time"
        elif m["why"] == "add":
            # the same bar as the scan's own cues: long enough, and not junk or a sign word ("Tan al 700", 3 frames)
            if m["fix_b"] - m["fix_a"] + 1 < min_frames or _junk(m) or _sign(dict(m, color=main_colour), main_colour):
                continue
            nid += 1
            cues.append({"id": nid, "seg": None, "segs": [], "r": m["r"], "pos": m["pos"], "a": m["fix_a"],
                         "b": m["fix_b"], "text": m["text"], "conf": 0.7, "italic": False, "color": "#ffffff",
                         "cands": [{"engine": "deep", "variant": "o", "k": 0, "text": m["text"], "conf": 0.7, "votes": 1}],
                         "img": m.get("img"), "review": True, "checked": False, "deep": "add"})
    cues.sort(key=lambda c: (c["a"], c.get("pos") == "top"))


def _text(lines):
    return vote.clean("\n".join(ln["text"] for ln in lines))


def _item(i, g, R):
    """One stretch of frames -> a cue (or None: nothing readable)."""
    cands = [{"engine": c["engine"], "variant": c["variant"], "k": c["k"], "text": _text(c["lines"]),
              "conf": (sum(l["conf"] for l in c["lines"]) / len(c["lines"])) if c["lines"] else 0.0,
              "italic": any(l.get("italic") for l in c["lines"])} for c in g["cands"]]
    seen_k = len({c["k"] for c in g["cands"]})
    if g.get("graphic", 0) and g["graphic"] >= seen_k:
        g["_why"] = "graphic"
        return None                              # a sign or screen in the picture, not a subtitle
    text, conf, best, distinct = vote.decide(cands)
    if not vote.key(text) or conf < 0.3 or (len(vote.key(text)) <= 1 and conf < 0.8):
        return None
    # italic leans right; a lean to the left is the letters' own shape
    it = g.get("shear", 0.0) >= 0.11 or (best and best.get("italic"))
    return {"seg": i, "segs": [i], "r": g["r"], "pos": R[g["r"]]["pos"], "a": g["a"], "b": g["b"], "text": text,
            "conf": conf, "cands": distinct, "italic": bool(it), "color": g.get("color"),
            "crop": g.get("crop"), "img": f"s{i}.jpg", "raw": cands}


_END = re.compile(r"[.?!,:;…\-]+$")


def _part_of(t1, t2):
    """One text is the other with whole lines missing from its end ("So what? -So watch out," and the same
    with its second line) - not a phrase that happens to be in it: "On the Internet." is its own cue before
    "He filmed us doing "stuff"\nand put it on the Internet." (01:20:41, it was swallowed)."""
    a = [vote.key(x) for x in t1.split("\n") if vote.key(x)]
    b = [vote.key(x) for x in t2.split("\n") if vote.key(x)]
    if len(a) == len(b):
        return a == b
    s, l = (a, b) if len(a) < len(b) else (b, a)
    return l[:len(s)] == s


def _same_cue(t1, t2, gap):
    """Two pieces back to back are one cue cut in two (picture moving behind it) - not two lines that only
    differ in punctuation ("No steps." then "No steps?") or in a letter or two. Real subtitle changes usually
    leave a gap of a few frames; a cut inside one cue leaves almost none."""
    if t1 == t2:
        return gap <= 8
    e1, e2 = _END.search(t1.strip()), _END.search(t2.strip())
    if (e1.group() if e1 else "") != (e2.group() if e2 else ""):
        return False                                  # a question, then the answer (or the other way)
    s = vote.sim(t1, t2)
    return gap <= 1 and s >= 0.85 or gap <= 0 and s >= 0.7 or gap <= 3 and s >= 0.92


SCRIPTS = (("hebrew", re.compile(r"[\u0590-\u05FF]")), ("arabic", re.compile(r"[\u0600-\u06FF]")),
           ("cyrillic", re.compile(r"[\u0400-\u04FF]")), ("hangul", re.compile(r"[\uAC00-\uD7AF]")),
           ("cjk", re.compile(r"[\u3040-\u30FF\u4E00-\u9FFF]")), ("latin", re.compile(r"[A-Za-z\u00C0-\u024F]")))
LANG_SCRIPT = {"en": "latin", "latin": "latin", "he": "hebrew", "ar": "arabic", "ru": "cyrillic", "ko": "hangul",
               "ja": "cjk", "zh": "cjk"}
GLUED = re.compile(r"^\d{3,}[^\W\d_]{1,3}[.,!?]*$")       # "12790n": a number on a screen read into a word
MIXED = re.compile(r"^(?=.*\d)(?=.*[^\W\d_])[\w'\"]+[.,!?]*$")  # "SN2N", "n7'np": letters and digits mixed
ORDINAL = re.compile(r"^\d+(?:st|nd|rd|th|s|am|pm|k|m|km|kg|cm|mm|ml|g|D|th's)?[.,!?]*$", re.I)
UNITS = {"st", "nd", "rd", "th", "s", "am", "pm", "k", "m", "km", "kg", "cm", "mm", "ml", "g"}


def _scripts(t):
    return {n: len(rx.findall(t)) for n, rx in SCRIPTS}


def lang_filter(cues, lang):
    """Lines that are not in the film's subtitle language/script (a sign or credit in another script), numbers
    glued to letters ("12790n") and lines of no real words next to real ones are taken out; the full reading
    stays as a choice ("before the filter"). A cue of nothing else is dropped."""
    tot = {}
    for c in cues:
        for n, v in _scripts(c["text"]).items():
            tot[n] = tot.get(n, 0) + v
    main = LANG_SCRIPT.get(lang)
    sure = bool(main)                                   # the language was set, not guessed
    if not main:
        allc = sum(tot.values()) or 1
        main = max(tot, key=tot.get) if tot else None
        if not main or tot[main] / allc < 0.85:
            return cues
    out = []
    for c in cues:
        lines, changed, odd = [], False, False
        for ln in c["text"].split("\n"):
            sc = _scripts(ln); n = sum(sc.values())
            if n >= 4 and sc.get(main, 0) / n < 0.4:
                changed = True; continue                        # another script
            toks = ln.split(" ")
            wt = [t for t in toks if re.search(r"\w", t)]
            weird = [t for t in wt if (re.search(r"\d[^\W\d_]|[^\W\d_]\d|\w\"\w", t) or t.count("'") >= 2)
                     and not ORDINAL.match(t)]               # contractions have one apostrophe - not weird
            if wt and len(weird) >= max(2, len(wt) / 2):
                lines.append((ln, True)); odd = True; continue      # "I'7'TIT U"y n7'np" - Hebrew read as Latin
            keep = [t for t in toks if not (GLUED.match(t) and re.sub(r"[\d.,!?]", "", t).lower() not in UNITS)
                    and not (MIXED.match(t) and not ORDINAL.match(t) and not words.known(t.strip(".,!?\"'")))]
            if len(keep) != len(toks):
                changed = True; ln = " ".join(keep).strip()
            if not vote.key(ln):
                continue
            if re.fullmatch(r"\d{1,3}", ln.strip()):
                lines.append((ln, True)); odd = True; continue      # "91" over a line of words
            alpha = [t for t in re.findall(r"[^\W\d_]{3,}", ln)]
            # no real word at all, and (in Latin script) no capital - names are capitalised, "nxsinmisn" is not
            if len(alpha) >= 2 and words.ratio(ln) == 0 and (main != "latin" or not any(t[0].isupper() for t in alpha)):
                odd = True
                lines.append((ln, True)); continue
            lines.append((ln, False))
        good = [l for l, bad in lines if not bad]
        if odd and good:                                         # gibberish next to real words: out
            lines = [(l, b) for l, b in lines if not b]; changed = True
        text = "\n".join(l for l, _ in lines)
        if not vote.key(text):
            if sure:
                continue                                         # nothing in the film's language
            c["conf"] = min(c["conf"], 0.6)                      # all in another script: keep, have a look
            out.append(c); continue
        if changed:
            c["cands"] = [{"engine": "filter", "variant": "", "text": c["text"], "conf": c["conf"], "votes": 0}] + \
                [k for k in c["cands"] if k["text"] != c["text"]]
            c["text"] = text
            c["filtered"] = True
        if odd and not changed:
            c["conf"] = min(c["conf"], 0.6)                      # only words no list knows: have a look
        out.append(c)
    return out


def _plate(c):
    """Only digits and marks, and not in the subtitles' white: a number plate or a sign ("27-896-35"). Numbers
    that are subtitles ("17.", "1,061,384.") are white like the rest."""
    if re.search(r"[^\W\d_]", c["text"]) or not re.search(r"\d", c["text"]):
        return False
    return not c.get("color") or not style.is_white(c["color"])


def _main_colour(cues):
    """The colour most cues are printed in (white in most films, yellow in some)."""
    from collections import Counter
    cs = [c.get("color") for c in cues if c.get("color")]
    if not cs:
        return None
    best = max(cs, key=lambda x: sum(1 for y in cs if style.near(x, y)))
    return best


def _sign(c, main=None):
    """A word on a sign or a logo read as a cue: "PEAVEY" on an amplifier (00:21:55), "BLAZER" - one line,
    1-3 words all in capitals, no sentence marks, and either not in the subtitles' white or no real word in it.
    A shout in capitals ("STOP!", "HELP ME") ends like a sentence or is made of real words in white."""
    t = c["text"].strip()
    if "\n" in t or re.search(r"[.?!…,？！。]", t) or re.search(r"[\u0590-\u05ff\u0600-\u06ff]", t):
        return False
    ws = re.findall(r"[^\W\d_]+", t)
    if not ws or len(ws) > 3 or not all(re.fullmatch(r"[A-Z]+", w) for w in ws) or not any(len(w) >= 3 for w in ws):
        return False
    # in the film's own subtitle colour (white, or yellow in a film with yellow subtitles) it must also have no real word
    same = (style.near(c["color"], main) if main and c.get("color") else
            bool(c.get("color")) and style.is_white(c["color"]))
    return not same or not any(words.known(w) for w in ws if len(w) >= 3)


def _gone(c, why, R=None):
    return {"a": c["a"], "b": c["b"], "text": c.get("text") or c.get("gtext") or "", "why": why,
            "r": c.get("r"), "pos": c.get("pos") or ((R or {}).get(c.get("r"), {}).get("pos", "bottom")),
            "img": c.get("img"), "crop": c.get("crop"), "color": c.get("color")}


SHORT_OK = {"ok", "no", "hi", "oh", "ah", "eh", "uh", "um", "so", "go", "me", "us", "we", "he", "ha", "yo"}


def _junk(c):
    """Bits of the picture read as text: "11", "re 120 2", "1 1 ふこ a 1" - no run of 3+ letters, not a short
    word on its own, and not a sentence (a subtitle "17." or "1,061,384." ends like one)."""
    t = c["text"].strip()
    if re.search(r"[^\W\d_]{3,}", t) or re.search(r"[.?!…]$", t) or re.search(r"[\u0590-\u05ff\u0600-\u06ff]{2,}", t):
        return False
    return not all(w.lower() in SHORT_OK for w in re.findall(r"[^\W\d_]+", t)) or not re.search(r"[^\W\d_]", t)


def build(segs, regs, info, lang, d, s=None, removed=None):
    """removed: filled with what was taken out as not subtitles (the end report can bring them back)."""
    tm = project.timing(d)
    R = {r["id"]: r for r in regs}
    fps = info["fps_num"] / info["fps_den"]
    removed = [] if removed is None else removed
    items = []
    for i, g in enumerate(segs):
        it = _item(i, g, R)
        if it:
            items.append(it)
        elif g.get("_why") == "graphic":
            removed.append(_gone(dict(g, img=f"s{i}.jpg" if g.get("crop") else None), "graphic", R))
    # one cue cut in two by the picture moving behind it: same text, back to back
    items.sort(key=lambda c: (c["r"], c["a"]))
    merged = []
    for c in items:
        p = merged[-1] if merged else None
        gap = c["a"] - p["b"] if p else 99
        kp, kc = vote.key(p["text"]) if p else "", vote.key(c["text"])
        if p and p["r"] == c["r"] and gap <= 3 and kc and kp and _part_of(p["text"], c["text"]):
            # two pieces of one cue on top of each other, one read with a line missing: keep the whole one
            if len(kc) > len(kp):
                c["segs"] = p["segs"] + c["segs"]; c["a"] = min(p["a"], c["a"]); c["b"] = max(p["b"], c["b"])
                merged[-1] = c
            else:
                p["segs"] = p["segs"] + c["segs"]; p["b"] = max(p["b"], c["b"])
            continue
        if p and p["r"] == c["r"] and _same_cue(p["text"], c["text"], gap):
            keep = p if p["conf"] >= c["conf"] else c
            raw = p["raw"] + c["raw"]                  # one vote over the readings of both halves
            text, conf, _, distinct = vote.decide(raw)
            p["segs"] = p["segs"] + c["segs"]
            p.update(text=text, conf=conf, cands=distinct, img=keep["img"], raw=raw,
                     crop=keep["crop"], italic=keep["italic"], color=keep["color"], b=max(p["b"], c["b"]))
            continue
        merged.append(c)
    merged.sort(key=lambda c: (c["a"], c["pos"] != "top"))
    # a piece taken for a sign right next to a cue with the same text is that cue's end (or start) - e.g. the
    # picture behind turned bright for a moment: give the time back to the cue, do not list it as removed
    keep_rm = []
    for r_ in removed:
        if r_["why"] != "graphic":
            keep_rm.append(r_); continue
        nb = [c for c in merged if c.get("r") == r_.get("r") and -3 <= r_["a"] - c["b"] - 1 <= 3 or
              c.get("r") == r_.get("r") and -3 <= c["a"] - r_["b"] - 1 <= 3]
        nb = [c for c in nb if r_.get("text") and vote.sim(c["text"], r_["text"]) >= 0.6]
        if nb:
            c = nb[0]; c["a"] = min(c["a"], r_["a"]); c["b"] = max(c["b"], r_["b"])
        else:
            keep_rm.append(r_)
    removed[:] = keep_rm
    if (s or {}).get("graphics", True):
        removed += [_gone(c, "plate") for c in merged if _plate(c)]
        merged = [c for c in merged if not _plate(c)]
        removed += [_gone(c, "junk") for c in merged if _junk(c)]
        merged = [c for c in merged if not _junk(c)]
        mc = _main_colour(merged)
        removed += [_gone(c, "sign") for c in merged if _sign(c, mc)]
        merged = [c for c in merged if not _sign(c, mc)]
    if (s or {}).get("lang_filter", True):
        kept = lang_filter(merged, lang)
        ids = {id(c) for c in kept}
        removed += [_gone(c, "lang") for c in merged if id(c) not in ids]
        merged = kept
    out = []
    for n, c in enumerate(merged, 1):
        c["id"] = n
        c["start"], c["end"] = tm(c["a"], c["b"])
        c["review"] = c["conf"] < 0.8
        c["checked"] = False
        c.pop("raw", None)
        out.append(c)
    return out


def reocr(d, ids, s, log=print, prog=_noop):
    """Read some cues again (after changing engines or the language)."""
    s = dict(DEFAULTS, **{k: v for k, v in (s or {}).items() if v is not None})
    p = project.load(d); data = project.cues(d)
    video, info = p["video"], p["info"]
    names = engines_for(s, log)
    eng = {n: ocr.engine(n, s["lang"], s["quality"], s["gpu"]) for n in names}
    R = {r["id"]: r for r in p["regions"]}
    want = [c for c in data["cues"] if c["id"] in set(ids) and c.get("crop")]
    fps = info["fps_num"] / info["fps_den"]
    H = info["height"]
    sdir = os.path.join(d, "surya_in"); os.makedirs(sdir, exist_ok=True)
    need = {}
    for c in want:
        L = c["b"] - c["a"] + 1
        fs = sorted(set([c["a"] + L // 2] + ([c["a"] + int(L * q) for q in (0.2, 0.4, 0.6, 0.8)] if L >= 10 and s["vote"] else [])))
        c["_cands"], c["_sv"] = [], []
        for k, f in enumerate(fs):
            need.setdefault(f, []).append((c, k))
    done = 0
    for f, fr in vio.frames_at(video, info["width"], H, [(f, f) for f in sorted(need)], fps=fps,
                               times=project.frame_times(d)):
        for c, k in need[f]:
            reg = R.get(c["r"]) or list(R.values())[0]
            th = reg["text_h"] * H
            X0, Y0, X1, Y1 = c["crop"]
            crop = np.ascontiguousarray(fr[Y0:Y1, X0:X1])
            boxes = None
            for n in [n for n in names if n != "surya"]:
                lines = eng[n].read(crop)
                c["_cands"].append({"engine": n, "variant": "o", "k": k, "text": _text(lines),
                                    "conf": sum(l["conf"] for l in lines) / len(lines) if lines else 0.0})
                boxes = boxes or [ln["box"] for ln in lines]
                if s["vote"]:
                    cv_img, _ = clean_variant(crop, scan.Ink(th, reg.get("v_fill", 235), s["sens"], wide=False,
                                              hues=reg.get("hues", []) if s.get("colour_filter", True) else None), th, boxes)
                    for v, img in (("c", cv_img), ("u", upscaled(crop))):
                        l2 = eng[n].read(img)
                        c["_cands"].append({"engine": n, "variant": v, "k": k, "text": _text(l2),
                                            "conf": sum(l["conf"] for l in l2) / len(l2) if l2 else 0.0})
            if "surya" in names:
                po = os.path.join(sdir, f"r{c['id']}_{k}.png"); cv2.imwrite(po, crop)
                c["_sv"].append((po, k, "o"))
                if s["vote"]:
                    pu = os.path.join(sdir, f"r{c['id']}_{k}_u.png"); cv2.imwrite(pu, upscaled(crop))
                    c["_sv"].append((pu, k, "u"))
        done += 1
        prog(0.8 * done / max(1, len(need)))
    if "surya" in names:
        jobs = [(c, p_, k, v) for c in want for p_, k, v in c["_sv"]]
        res = eng["surya"].read_paths([j[1] for j in jobs])
        for (c, _, k, v), lines in zip(jobs, res):
            c["_cands"].append({"engine": "surya", "variant": v, "k": k, "text": _text(lines),
                                "conf": sum(l["conf"] for l in lines) / len(lines) if lines else 0.0})
    shutil.rmtree(sdir, ignore_errors=True)
    for c in want:
        text, conf, _, distinct = vote.decide(c.pop("_cands"))
        c.pop("_sv", None)
        if vote.key(text):
            c.update(text=text, conf=conf, cands=distinct, review=conf < 0.8, checked=False)
    if s.get("claude") and s.get("claude_key"):
        from . import claude
        claude.check(d, data["cues"], s, log=log, only=[c["id"] for c in want if c.get("review")])
    project.save_cues(d, data)
    prog(1.0)
    return len(want)
