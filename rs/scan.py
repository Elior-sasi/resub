"""Finding the subtitles in time and place.

1. regions(): where on the screen the subtitles are (bottom, and the top when signs/second speakers show
   there), how tall the letters are and how bright their fill is - from OCR on ~50 frames across the video.
2. scan(): one pass over every frame of the video, only the subtitle bands, small. In each frame the
   "ink" = bright pixels that touch a dark outline/shadow (what burned-in subtitles look like), kept only in
   letter-sized pieces. A cue starts when ink appears and ends when it disappears or changes to other ink.
   Frame exact: every frame is looked at, no sampling."""
import subprocess
import numpy as np, cv2
from . import vio

DEFAULT = {"sens": 0.5, "min_frames": 6, "dark": 72}


def _norm_box(b, w, h):
    return [b[0] / w, b[1] / h, b[2] / w, b[3] / h]


def regions(video, info, eng, n=48, log=print, prog=None, any_text=False, rng=None, N=None, on_sample=None):
    """Sample frames, OCR them, and find the bands where centred text keeps showing up.
    any_text: the engine cannot read this language (Hebrew) - its boxes still say where text is."""
    W, H = info["width"], info["height"]
    N = max(1, N or vio.count_frames(video) or int(info["duration"] * info["fps"]))
    A, B = rng if rng else (0, N - 1)                  # only inside the marked range
    L = max(1, B - A + 1)
    idx = sorted(set(A + int(L * (0.04 + 0.92 * k / max(1, n - 1))) for k in range(n)))
    sw = min(W, 1280); sh = int(round(H * sw / W / 2)) * 2
    hits = []                            # (pos, box norm, v_fill)
    done = 0
    for i, fr in _frames_seek(video, info, idx, sw, sh):
        lines_ = eng.read(fr)
        if on_sample:
            on_sample(done, len(idx), fr, [ln["box"] for ln in lines_])
        for ln in lines_:
            t = ln["text"].strip()
            if (ln["conf"] < 0.75 or len(t) < 2) and not any_text:
                continue
            b = _norm_box(ln["box"], sw, sh)
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            if abs(cx - 0.5) > 0.2:
                continue                      # subtitles are centred; text off to the side is in the picture
            x0, y0, x1, y1 = [int(v) for v in ln["box"]]
            crop = fr[max(0, y0):y1, max(0, x0):x1]
            v = float(np.percentile(crop.max(axis=2), 92)) if crop.size else 255
            hue = None
            if crop.size:
                vv = crop.max(axis=2)
                core = crop[vv >= np.percentile(vv, 85)]
                if len(core):
                    hsv = cv2.cvtColor(core.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
                    if np.median(hsv[:, 1]) >= 70:
                        hue = int(np.median(hsv[:, 0]))
            pos = "bottom" if cy > 0.55 else "top" if cy < 0.33 else None
            if pos:
                hits.append((pos, b, v, i, hue))
        done += 1
        if prog:
            prog(done / len(idx))
    out = []
    for pos in ("bottom", "top"):
        hs = [h for h in hits if h[0] == pos]
        frames_with = len(set(h[3] for h in hs))
        need = 3 if pos == "bottom" else max(3, int(0.12 * len(idx)))
        if frames_with < need:
            continue
        ys0 = np.array([h[1][1] for h in hs]); ys1 = np.array([h[1][3] for h in hs])
        th = float(np.median(ys1 - ys0))
        y0 = float(np.percentile(ys0, 3)) - 0.6 * th; y1 = float(np.percentile(ys1, 97)) + 0.6 * th
        if y1 - y0 < 2.4 * th:                  # room for a second line
            if pos == "bottom":
                y0 = y1 - 2.4 * th
            else:
                y1 = y0 + 2.4 * th
        # as wide as the subtitles were seen, centred, with room for longer lines
        half = max(0.5 - min(h[1][0] for h in hs), max(h[1][2] for h in hs) - 0.5) + 0.06
        half = float(np.clip(half, 0.2, 0.48))
        hues = [h[4] for h in hs if h[4] is not None]
        keep = []
        for hu in sorted(set(hues)):
            if sum(1 for x in hues if min(abs(x - hu), 180 - abs(x - hu)) <= 8) >= 2 and \
                    all(min(abs(k - hu), 180 - abs(k - hu)) > 8 for k in keep):
                keep.append(hu)
        out.append({"id": pos, "pos": pos, "x0": 0.5 - half, "x1": 0.5 + half, "y0": max(0.0, y0), "y1": min(1.0, y1),
                    "text_h": th, "v_fill": float(np.median([h[2] for h in hs])), "hues": keep, "auto": True, "n": frames_with})
    if not any(r["pos"] == "bottom" for r in out):
        out.insert(0, {"id": "bottom", "pos": "bottom", "x0": 0.03, "x1": 0.97, "y0": 0.72, "y1": 0.97,
                       "text_h": 0.05, "v_fill": 235.0, "auto": False, "n": 0})
        log("לא נמצאו כתוביות בדגימה - אזור ברירת מחדל בתחתית המסך")
    for r in out:
        log(f"אזור {'תחתון' if r['pos'] == 'bottom' else 'עליון'}: {round(r['y0'] * 100)}%-{round(r['y1'] * 100)}% מגובה המסך, "
            f"{round(r['x0'] * 100)}%-{round(r['x1'] * 100)}% מהרוחב"
            + (f", כתוביות צבעוניות בגוון {r['hues']}" if r.get("hues") else "")
            + (f", נמצא ב-{r['n']} פריימים לדוגמה" if r["n"] else ""))
    return out


def _frames_seek(video, info, idx, sw, sh):
    """The sample frames by seeking to each one (a long film is not decoded from start to end for ~50 frames)."""
    for i in idx:
        t = max(0.0, i / info["fps"])
        cmd = [vio.FFMPEG, "-v", "error", "-ss", f"{t:.3f}", "-i", video, "-map", "0:v:0", "-frames:v", "1",
               "-vf", f"scale={sw}:{sh}:flags=area", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        r = subprocess.run(cmd, capture_output=True, **vio.NOWIN)
        n = sw * sh * 3
        if len(r.stdout) >= n:
            yield i, np.frombuffer(r.stdout[:n], np.uint8).reshape(sh, sw, 3)


def _frames_scaled(video, info, idx, sw, sh):
    """Only frames `idx`, scaled, one decode pass."""
    if not idx:
        return
    expr = "+".join(f"eq(n\\,{i})" for i in idx)
    cmd = [vio.FFMPEG, "-v", "error", "-i", video, "-map", "0:v:0", "-vf", f"select={expr},scale={sw}:{sh}:flags=area",
           "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, **vio.NOWIN)
    n = sw * sh * 3
    try:
        for i in idx:
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            yield i, np.frombuffer(buf, np.uint8).reshape(sh, sw, 3)
    finally:
        p.stdout.close(); p.kill(); p.wait()


# ------------------------------------------------------------------ ink
def vmax(bgr):
    """Brightest channel per pixel - with OpenCV (numpy's max over the last axis is ~10x slower)."""
    if bgr.ndim == 2:
        return bgr
    b, g, r = cv2.split(bgr)
    return cv2.max(cv2.max(b, g), r)


class Ink:
    """Letter pixels of burned-in subtitles in one band: bright fill touching a dark edge, in letter-sized pieces,
    in the subtitles' own colours (learned from the sample frames), sitting side by side in a row like letters
    of a line - a lone bright edge in the picture is none of these."""

    def __init__(self, text_h_px, v_fill, sens=0.5, dark=72, hues=None, rows=True, wide=True):
        self.th = max(6.0, float(text_h_px))
        # the fill threshold: a little under the subtitles' own brightness; lower with more sensitivity
        self.v_lo = float(np.clip(v_fill - 40 - 50 * sens, 110, 215))
        self.dark = dark
        self.rad = max(2, int(round(0.16 * self.th)))
        self.k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * self.rad + 1, 2 * self.rad + 1))
        self.min_area = max(3, int(0.015 * self.th * self.th))
        self.hues = None if hues is None else [int(h) for h in hues]
        self.rows = rows
        self.wide = wide                    # drop wide bright areas (scan: yes; the picture to read: no, it
                                            # would also eat letters standing on a white background)
        self.krow = np.ones((1, max(3, int(round(0.9 * self.th)))), np.uint8)
        w = max(3, int(round(0.3 * self.th)))
        self.kwide = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (w, w))

    def _colour_ok(self, bgr):
        """White/grey fill always; coloured fill only in a hue the subtitles were seen in (plus yellow)."""
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        h, sat = hsv[..., 0], hsv[..., 1]
        ok = sat < 70
        for hue in self.hues + [28]:                        # 28 = yellow (OpenCV hue is 0..179)
            dh = np.abs(h.astype(np.int16) - hue)
            ok |= np.minimum(dh, 180 - dh) <= 10
        return ok

    def mask(self, bgr, v=None):
        if v is None:
            v = vmax(bgr)
        bright = v >= self.v_lo
        if self.hues is not None:
            bright &= self._colour_ok(bgr)
        bright = bright.astype(np.uint8)
        # letter strokes are thin: a wide bright area (a white wall or sky) next to the outline is not fill
        wide = cv2.morphologyEx(bright, cv2.MORPH_OPEN, self.kwide) if self.wide else None
        if wide is not None and wide.any():
            bright &= 1 - cv2.dilate(wide, self.k)
        dark = (v <= self.dark).astype(np.uint8)
        m = bright & cv2.dilate(dark, self.k)
        n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n <= 1:
            return np.zeros(m.shape, bool)
        h, w, a = st[:, cv2.CC_STAT_HEIGHT], st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_AREA]
        fill = a / np.maximum(1, h * w)
        solid_ok = (fill < 0.92) | (w < 0.3 * self.th) | (h < 0.35 * self.th)     # I, l, 1, dots and dashes are solid
        ok = (h >= 0.12 * self.th) & (h <= 1.6 * self.th) & (w <= 3.5 * self.th) & (a >= self.min_area) & solid_ok
        ok[0] = False
        out = ok[lab]
        if self.rows and out.any():
            # letters of a line: pieces close side by side. Join neighbours sideways; keep groups of 2+ pieces
            chains = cv2.dilate(out.astype(np.uint8), self.krow)
            nc, clab, cst, _ = cv2.connectedComponentsWithStats(chains, connectivity=8)
            idx = np.nonzero(ok)[0]
            cy = np.clip(cen[idx, 1].astype(int), 0, m.shape[0] - 1); cx = np.clip(cen[idx, 0].astype(int), 0, m.shape[1] - 1)
            ch = clab[cy, cx]
            cnt = np.bincount(ch[ch > 0], minlength=nc)
            keep = (cnt >= 2) & (cst[:, cv2.CC_STAT_HEIGHT] <= 2.2 * self.th)
            keep[0] = False
            out &= keep[clab]
        return out


def _diff(a, b, k3):
    """How different two ink masks are (0 same .. 1 nothing in common), 1 px of jitter forgiven."""
    sa, sb = int(a.sum()), int(b.sum())
    if sa + sb == 0:
        return 0.0
    da = cv2.dilate(a.astype(np.uint8), k3).astype(bool); db = cv2.dilate(b.astype(np.uint8), k3).astype(bool)
    return float((a & ~db).sum() + (b & ~da).sum()) / (sa + sb)


class Track:
    """Cue boundaries in one band, frame by frame. It is fed the "stable" ink of each frame (ink here and in
    the frame before), so a moving picture does not count as a change - subtitles stand still. A cue that
    is visible from frame a shows up in the stable ink from a+1; the start is set back by that frame."""

    def __init__(self, rid, ink, min_frames=6, sens=0.5):
        self.rid, self.ink, self.min_frames = rid, ink, min_frames
        self.present = max(12, int(0.12 * ink.th * ink.th))      # about a third of a letter: a lone "Yeah." on a bright table had 0.17
        self.thr = 0.42 + 0.2 * (0.5 - sens)                      # how much change starts a new cue
        self.k3 = np.ones((3, 3), np.uint8)
        self.cur = None
        self.out = []
        self.prev_here = False
        self.buf = {}                 # frame -> brightness of the band (the last ~24 frames), for fades
        self.pending = []             # closed cues waiting for the frames after them (fade-out)
        self.last = None
        self.last_b = -1
        self.k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def keep(self, f, v):
        self.buf[f] = v
        self.buf.pop(f - 24, None)

    def _contrast(self, f, M, ring):
        v = self.buf.get(f)
        if v is None:
            return None
        return float(v[M].mean()) - float(v[ring].mean())

    def _fade(self, M, frames_in, frames_out, limit):
        """Walk from the cue's edge outwards while the cue is still there, only fainter (fading in or out):
        contrast of its letters against the ring around them between 25% and 90% of full, and falling."""
        if M is None or M.sum() < 10:
            return None
        ring = cv2.dilate(M.astype(np.uint8), self.k5).astype(bool) & ~M
        full = [c for c in (self._contrast(f, M, ring) for f in frames_in) if c is not None]
        if not full:
            return None
        full = float(np.median(full))
        if full < 20:
            return None
        edge, last = None, full
        for f in frames_out:
            if not limit(f):
                break
            c = self._contrast(f, M, ring)
            if c is None or c < 0.25 * full or c > 0.9 * full or c > last * 1.05:
                break
            edge, last = f, c
        return edge
    def _open(self, a, f, m, c):
        ys, xs = np.nonzero(m)
        self.cur = {"r": self.rid, "a": a, "ref": m, "refc": c, "last": f, "cnt": [(f, c)], "chg": 0, "chg_at": 0,
                    "chg_gap": False, "miss": 0, "box": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]}

    def _fade_in(self, c):
        """Frames before the start where the same cue was already there, fading in."""
        c["sref"] = True
        a = c["a"]
        prev_b = self.last_b
        e = self._fade(c["ref"], range(a + 2, min(c["last"], a + 8) + 1), range(a - 1, a - 9, -1), lambda f: f > prev_b)
        if e is not None:
            c["a"] = e

    def _close(self):
        c = self.cur; self.cur = None
        if c is None:
            return
        if not c.get("sref"):
            self._fade_in(c)
        c["b"] = c["last"]
        c["cnt"] = [(f, n) for f, n in c["cnt"] if f <= c["b"]]
        if c["b"] - c["a"] + 1 >= self.min_frames and c["cnt"] and max(n for _, n in c["cnt"]) >= self.present * 1.5:
            self.pending.append(c)
            self.last_b = c["b"]

    def _settle(self, f, final=False):
        """Cues whose 8 frames after the end are in: look for a fade-out there, then hand them out."""
        keep = []
        for c in self.pending:
            if not final and f < c["b"] + 9:
                keep.append(c); continue
            nxt = self.cur["a"] if self.cur is not None and self.cur["a"] > c["b"] else 10 ** 12
            b = c["b"]
            e = self._fade(c["ref"], range(max(c["a"], b - 7), b - 1), range(b + 1, b + 9), lambda g: g < nxt)
            if e is not None:
                c["b"] = e
            self.out.append({k: c[k] for k in ("r", "a", "b", "cnt", "box")})
        self.pending = keep

    def _grow(self, m):
        ys, xs = np.nonzero(m)
        bx = self.cur["box"]
        self.cur["box"] = [min(bx[0], int(xs.min())), min(bx[1], int(ys.min())), max(bx[2], int(xs.max())), max(bx[3], int(ys.max()))]

    def push(self, f, m):
        self.last = m                  # what is counted now (the live view paints it)
        if self.pending:
            self._settle(f)
        if self.cur is not None and not self.cur.get("sref") and f - self.cur["a"] >= 9:
            self._fade_in(self.cur)
        c = int(m.sum())
        here = c >= self.present
        cur = self.cur
        was = self.prev_here
        self.prev_here = here
        if cur is None:
            if here:
                self._open(max(0, f - 1), f, m, c)
            return
        if not here:
            cur["miss"] += 1; cur["chg"] = 0
            if cur["miss"] >= 2:
                self._close()
            return
        d = _diff(cur["ref"], m, self.k3)
        if f - cur["a"] < 8 and c >= cur["refc"] * 0.9 and cur["chg"] == 0:   # fading in: the cue keeps growing
            cur["ref"], cur["refc"] = m, c
            d = 0.0
        if d <= self.thr:
            cur.update(last=f, miss=0, chg=0)
            cur["cnt"].append((f, c)); self._grow(m)
            return
        if cur["chg"] == 0:
            cur["chg_at"], cur["chg_gap"] = f, not was
        cur["chg"] += 1; cur["miss"] = 0
        if cur["chg"] >= 2:                            # two frames in a row that are another cue
            at, gap = cur["chg_at"], cur["chg_gap"]
            self._close()
            self._open(at - 1 if gap else at, f, m, c)

    def end(self, f):
        if self.cur is not None:
            self._close()
        self._settle(f, final=True)


def plan(info, regions, aw=None):
    """Analysis size and the pixel rows of each band at that size."""
    W, H = info["width"], info["height"]
    aw = aw or (min(W, 960) // 2 * 2)
    ah = int(round(H * aw / W / 2)) * 2
    bands = []
    for r in regions:
        y0 = int(r["y0"] * ah) // 2 * 2; y1 = min(ah, int(np.ceil(r["y1"] * ah / 2)) * 2)
        x0 = int(r["x0"] * aw); x1 = int(np.ceil(r["x1"] * aw))
        bands.append({"id": r["id"], "y0": y0, "y1": max(y0 + 8, y1), "x0": x0, "x1": x1})
    return aw, ah, bands


def scan(video, info, regions, opts=None, prog=None, n_frames=None, hw=True, rng=None, tick=None):
    """Every frame (of the marked range `rng` = [first, last] frame, if given), only the bands.
    Returns segments [{r, a, b, cnt, box (analysis px in band)}] and the frame after the last one read."""
    o = dict(DEFAULT, **(opts or {}))
    aw, ah, bands = plan(info, regions)
    s = aw / info["width"]
    tracks = []
    for r, b in zip(regions, bands):
        ink = Ink(r["text_h"] * ah, r.get("v_fill", 235), o["sens"], o["dark"],
                  hues=r.get("hues", []) if o.get("colour", True) else None)
        tracks.append(Track(r["id"], ink, o["min_frames"], o["sens"]))
    crops = [f"[s{i}]crop={aw}:{b['y1'] - b['y0']}:0:{b['y0']}[c{i}]" for i, b in enumerate(bands)]
    if len(bands) == 1:
        vf = f"scale={aw}:{ah}:flags=area,crop={aw}:{bands[0]['y1'] - bands[0]['y0']}:0:{bands[0]['y0']}"
    else:
        vf = (f"scale={aw}:{ah}:flags=area,split={len(bands)}" + "".join(f"[s{i}]" for i in range(len(bands))) + ";"
              + ";".join(crops) + ";" + "".join(f"[c{i}]" for i in range(len(bands))) + f"vstack=inputs={len(bands)}")
    rows = sum(b["y1"] - b["y0"] for b in bands)
    N = n_frames or vio.count_frames(video) or int(info["duration"] * info["fps"])
    A, B = (int(rng[0]), int(rng[1])) if rng else (0, None)
    if rng:
        vf = f"trim=start_frame={A}:end_frame={B + 1}," + vf
        N = B - A + 1
    f = _run(video, vf, aw, rows, bands, tracks, N, prog, hw, A, tick)
    if f == A and hw:                          # a decoder that would not start on the card: once more on the CPU
        for t in tracks:
            t.out.clear(); t.cur = None
        f = _run(video, vf, aw, rows, bands, tracks, N, prog, False, A, tick)
    segs = []
    for t, b in zip(tracks, bands):
        t.end(f)
        for g in t.out:
            g["band"] = [b["x0"], b["y0"], b["x1"], b["y1"]]
            g["scale"] = s
            segs.append(g)
    segs.sort(key=lambda g: (g["a"], g["r"]))
    return segs, f


def _run(video, vf, aw, rows, bands, tracks, N, prog, hw, f0=0, tick=None):
    """tick(frame, cues found so far) every 25 frames: the live counter in the app."""
    cmd = [vio.FFMPEG, "-v", "error"] + (["-hwaccel", "auto"] if hw else []) + \
          ["-i", video, "-map", "0:v:0", "-vf", vf, "-fps_mode", "passthrough", "-frames:v", str(N),
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=aw * rows * 3 * 8, **vio.NOWIN)
    n = aw * rows * 3
    f = f0
    prev = [None] * len(tracks)
    try:
        while True:
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            img = np.frombuffer(buf, np.uint8).reshape(rows, aw, 3)
            y = 0
            for k, (t, b) in enumerate(zip(tracks, bands)):
                h = b["y1"] - b["y0"]
                band = np.ascontiguousarray(img[y:y + h, b["x0"]:b["x1"]])
                v = vmax(band)
                t.keep(f, v)
                m = t.ink.mask(band, v)
                t.push(f, m & prev[k] if prev[k] is not None else np.zeros_like(m))
                prev[k] = m
                y += h
            f += 1
            if prog and f % 50 == 0:
                prog(min(0.999, (f - f0) / max(1, N)))
            if tick and f % 25 == 0:
                tick(f, sum(len(t.out) + len(t.pending) + (t.cur is not None) for t in tracks),
                     {"w": aw, "bands": [(b["x0"], b["y0"], b["x1"], b["y1"], t.last) for t, b in zip(tracks, bands)]})
    finally:
        p.stdout.close(); p.kill(); p.wait()
    return f
