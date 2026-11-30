"""Video -> cues: where the subtitles are, when each one starts and ends (every frame), what it says
(engines voting), how it looks (italic, colour, top/bottom)."""
import os, shutil, time
import numpy as np, cv2
from . import vio, scan, ocr, vote, style, project

DEFAULTS = {"lang": "auto", "paddle": True, "surya": True, "vote": True, "quality": "small", "sens": 0.5,
            "min_frames": 6, "gpu": True, "picks": 5, "tesseract": False}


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
    X0 = int(max(0, (bx0 + x0) / s - 0.7 * th)); X1 = int(min(W, (bx0 + x1 + 1) / s + 0.7 * th))
    Y0 = int(max(0, (by0 + y0) / s - 0.45 * th)); Y1 = int(min(H, (by0 + y1 + 1) / s + 0.45 * th))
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


def upscaled(crop):
    """Twice the size, sharp: small letters (720p, signs) read better."""
    up = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    return cv2.addWeighted(up, 1.5, cv2.GaussianBlur(up, (0, 0), 1.2), -0.5, 0)


def half(lines):
    """Boxes read on the doubled picture, back in the crop's pixels."""
    for ln in lines:
        ln["box"] = [v / 2 for v in ln["box"]]
    return lines


# ------------------------------------------------------------------ run
def run(d, s, log=print, prog=_noop, stage=_noop):
    """The whole job for project folder d with settings s."""
    s = dict(DEFAULTS, **{k: v for k, v in (s or {}).items() if v is not None})
    p = project.load(d)
    video, info = p["video"], p["info"]
    if not os.path.exists(video):
        raise RuntimeError("קובץ הווידאו לא נמצא: " + video)
    names = engines_for(s, log)
    lang = s["lang"]
    fast = [n for n in names if n != "surya"]
    det = ocr.engine("paddle", lang if ocr.can_read("paddle", lang) else "auto", "small", s["gpu"])
    eng = {n: ocr.engine(n, lang, s["quality"], s["gpu"]) for n in names}
    if "paddle" in eng:
        log("PaddleOCR רץ על " + ("כרטיס המסך" if eng["paddle"].gpu else "המעבד"))
    N = vio.count_frames(video) or int(info["duration"] * info["fps"])
    rng = p.get("range")
    if rng:
        rng = [max(0, int(rng[0])), min(N - 1, int(rng[1]))]
        if rng[1] <= rng[0]:
            rng = None
    t0 = time.time()

    stage("מאתר את אזור הכתוביות", 0.0, 0.06)
    regs = p.get("regions")
    if not regs or all(r.get("auto") for r in regs) and not p.get("regions_locked"):
        regs = scan.regions(video, info, det, log=log, prog=prog, any_text=not ocr.can_read("paddle", lang), rng=rng)
        p["regions"] = regs; project.save(d, p)
    else:
        log("משתמש באזורים שסימנת")
    R = {r["id"]: r for r in regs}

    stage("סורק כל פריים", 0.06, 0.42)
    if rng:
        fps = info["fps_num"] / info["fps_den"]
        log(f"רק הטווח שסימנת: {vio_tc(rng[0], fps)} עד {vio_tc(rng[1], fps)}")
    segs, end = scan.scan(video, info, regs, {"sens": s["sens"], "min_frames": s["min_frames"]}, prog=prog, n_frames=N, rng=rng)
    nf = end - (rng[0] if rng else 0)
    log(f"נסרקו {nf} פריימים, נמצאו {len(segs)} קטעים עם טקסט ({round(time.time() - t0)} שניות)")

    stage("קורא את הטקסט", 0.42, 0.9 if "surya" in names else 0.96)
    shutil.rmtree(os.path.join(d, "crops"), ignore_errors=True)
    os.makedirs(os.path.join(d, "crops"), exist_ok=True)
    sdir = os.path.join(d, "surya_in")
    shutil.rmtree(sdir, ignore_errors=True)
    if "surya" in names:
        os.makedirs(sdir, exist_ok=True)
    need = {}
    for i, g in enumerate(segs):
        g["picks"] = picks(g, s["picks"] if s["vote"] else 1)
        g["cands"] = []; g["svar"] = []
        for k, f in enumerate(g["picks"]):
            need.setdefault(f, []).append((i, k))
    inks = {}
    W, H = info["width"], info["height"]
    done = 0
    for f, fr in vio.frames_at(video, W, H, [(f, f) for f in sorted(need)]):
        for i, k in need.get(f, []):
            g = segs[i]; reg = R[g["r"]]
            th = reg["text_h"] * H
            if g["r"] not in inks:
                inks[g["r"]] = scan.Ink(th, reg.get("v_fill", 235), s["sens"])
            X0, Y0, X1, Y1 = crop_box(g, reg, info)
            crop = np.ascontiguousarray(fr[Y0:Y1, X0:X1])
            boxes = None
            for n in fast:
                lines = eng[n].read(crop)
                g["cands"].append({"engine": n, "variant": "o", "k": k, "lines": lines})
                if n == "paddle":                  # Paddle's boxes are tight; Tesseract's take in picture edges
                    boxes = boxes or [ln["box"] for ln in lines]
            if k == 0:
                if boxes:                          # the picture for review: just the text, with some room
                    m_ = 0.6 * th
                    tx0 = int(max(0, X0 + min(b[0] for b in boxes) - m_)); tx1 = int(min(W, X0 + max(b[2] for b in boxes) + m_))
                    ty0 = int(max(0, Y0 + min(b[1] for b in boxes) - m_ * 0.6)); ty1 = int(min(H, Y0 + max(b[3] for b in boxes) + m_ * 0.6))
                    g["crop"] = [tx0, ty0, tx1, ty1]
                else:
                    g["crop"] = [X0, Y0, X1, Y1]
                a_, b_, c_, d_ = g["crop"]
                cv2.imwrite(os.path.join(d, "crops", f"s{i}.jpg"), fr[b_:d_, a_:c_], [cv2.IMWRITE_JPEG_QUALITY, 92])
            if s["vote"] or not fast:
                cv_img, m = clean_variant(crop, inks[g["r"]], th, boxes)
                up = upscaled(crop)
                for n in fast:
                    g["cands"].append({"engine": n, "variant": "c", "k": k, "lines": eng[n].read(cv_img)})
                    g["cands"].append({"engine": n, "variant": "u", "k": k, "lines": half(eng[n].read(up))})
                if k == 0:
                    g["shear"] = style.italic(m)
                    g["color"] = style.colour(crop, m)
                if "surya" in names:
                    po, pc, pu = (os.path.join(sdir, f"{i}_{k}_{v}.png") for v in "ocu")
                    cv2.imwrite(po, crop); cv2.imwrite(pc, cv_img); cv2.imwrite(pu, up)
                    g["svar"] += [(po, k, "o"), (pc, k, "c"), (pu, k, "u")]
            elif k == 0:
                _, m = clean_variant(crop, inks[g["r"]], th, boxes)
                g["shear"] = style.italic(m); g["color"] = style.colour(crop, m)
        done += 1
        prog(done / max(1, len(need)))

    if "surya" in names:
        stage("Surya קורא את הטקסט", 0.9, 0.96)
        jobs = [(i, p_, k, v) for i, g in enumerate(segs) for p_, k, v in g["svar"]]
        res = eng["surya"].read_paths([j[1] for j in jobs], prog=prog)
        for (i, _, k, v), lines in zip(jobs, res):
            segs[i]["cands"].append({"engine": "surya", "variant": v, "k": k, "lines": lines})
        shutil.rmtree(sdir, ignore_errors=True)

    stage("מאחד ובודק", 0.96, 1.0)
    cues = build(segs, regs, info, lang, d)
    data = {"cues": cues, "made": time.time(), "settings": s, "engines": names, "frames": nf}
    project.save_cues(d, data)
    rv = sum(1 for c in cues if c["review"])
    log(f"{len(cues)} כתוביות" + (f", {rv} מסומנות לבדיקה" if rv else "") + f" ({round(time.time() - t0)} שניות)")
    prog(1.0)
    return data


def _text(lines):
    return vote.clean("\n".join(ln["text"] for ln in lines))


def build(segs, regs, info, lang, d):
    R = {r["id"]: r for r in regs}
    fps = info["fps_num"] / info["fps_den"]
    items = []
    for i, g in enumerate(segs):
        cands = [{"engine": c["engine"], "variant": c["variant"], "k": c["k"], "text": _text(c["lines"]),
                  "conf": (sum(l["conf"] for l in c["lines"]) / len(c["lines"])) if c["lines"] else 0.0,
                  "italic": any(l.get("italic") for l in c["lines"])} for c in g["cands"]]
        text, conf, best, distinct = vote.decide(cands)
        raw = cands
        if not vote.key(text) or conf < 0.3 or (len(vote.key(text)) <= 1 and conf < 0.8):
            continue
        # italic leans right; a lean to the left is the letters' own shape
        it = g.get("shear", 0.0) >= 0.11 or (best and best.get("italic"))
        items.append({"seg": i, "r": g["r"], "pos": R[g["r"]]["pos"], "a": g["a"], "b": g["b"], "text": text,
                      "conf": conf, "cands": distinct, "italic": bool(it), "color": g.get("color"),
                      "crop": g.get("crop"), "img": f"s{i}.jpg", "raw": raw})
    # one cue cut in two by the picture moving behind it: same text, back to back
    items.sort(key=lambda c: (c["r"], c["a"]))
    merged = []
    for c in items:
        p = merged[-1] if merged else None
        gap = c["a"] - p["b"] if p else 99
        if p and p["r"] == c["r"] and (gap <= 8 and vote.sim(p["text"], c["text"]) >= 0.85 or
                                       gap <= 2 and vote.sim(p["text"], c["text"]) >= 0.7):
            keep = p if p["conf"] >= c["conf"] else c
            raw = p["raw"] + c["raw"]                  # one vote over the readings of both halves
            text, conf, _, distinct = vote.decide(raw)
            p.update(text=text, conf=conf, cands=distinct, img=keep["img"], raw=raw,
                     crop=keep["crop"], italic=keep["italic"], color=keep["color"], b=max(p["b"], c["b"]))
            continue
        merged.append(c)
    merged.sort(key=lambda c: (c["a"], c["pos"] != "top"))
    out = []
    for n, c in enumerate(merged, 1):
        c["id"] = n
        c["start"] = round(c["a"] / fps, 3)
        c["end"] = round((c["b"] + 1) / fps, 3)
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
    for f, fr in vio.frames_at(video, info["width"], H, [(f, f) for f in sorted(need)]):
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
                    cv_img, _ = clean_variant(crop, scan.Ink(th, reg.get("v_fill", 235), s["sens"]), th, boxes)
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
    project.save_cues(d, data)
    prog(1.0)
    return len(want)
