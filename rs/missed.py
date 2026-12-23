"""After the cues are made: places where a subtitle may have been missed.

1. Deep check: a full reading of one frame every second inside cues and four a second in the gaps between
   them, across the whole film - the scan looks at every frame but only for subtitle "ink"; a subtitle with
   little ink (a short word on a bright table, a thin outline on a pale wall) can stay under its threshold.
   Text where there is no cue -> "gap"; text in a cue that the cue does not have (a line missed) -> "diff".
2. Speech with no subtitle: the sound track's non-silent stretches (0.4-8 s) that no cue covers.
The result goes to cues.json 'missed' for the report: [{a, b, text, why, img}]."""
import os, re, subprocess
import numpy as np, cv2
from . import vio, vote, words


def _read_ok(text):
    """Enough letters to be a reading, not noise: a 3-letter run, 2 Hebrew/CJK letters, or a short real word that
    ends like a sentence ("No." "Hi!" "OK?" - "No." at 00:15:38 of Bonjour was read by the deep check and thrown
    away here for having only 2 letters, 2026-12-23)."""
    t = text.strip()
    if re.search(r"[^\W\d_]{3,}", t) or re.search(r"[֐-׿؀-ۿ぀-鿿]{2,}", t):
        return True
    ws = re.findall(r"[^\W\d_]+", t)
    return bool(ws) and all(len(w) >= 2 and words.known(w) for w in ws) and bool(re.search(r"[.?!…]\W*$", t))


HEB = re.compile(r"[\u0590-\u05FF\u0600-\u06FF]")


def keep_text(text):
    """Only what reads like a subtitle: lines of real words (Hebrew read as Latin, shop signs "STIK", "DYON" and
    credits in columns go); at most 2 lines (a shirt print "old shirt / different / day", credits); not a
    Title Case Line Of Many Words (end credits); in Latin, starts like a sentence (capital, dash, quote, "...")
    and a single word ends like one ("Yeah." "Ziva!" - not "rent", "Same"). Returns the lines kept or ""."""
    raw = [l for l in text.split("\n") if vote.key(l)]
    if len(raw) > 2:
        return ""
    out = []
    for ln in raw:
        s = ln.strip()
        toks = re.findall(r"[\w']+", s)
        if any(re.search(r"\d", t) and re.search(r"[^\W\d_]", t) for t in toks):
            continue                                        # "Ta87", "J7": a sign or Hebrew read as Latin
        if any(t.count("'") >= 2 or t.startswith("'") and len(t) > 2 for t in toks):
            continue                                        # "'piv", "nJORg'on'"
        if any(re.search(r"[a-z][A-Z]|^[A-Z]{2,}[a-z]", t) for t in toks):
            continue                                        # "INn", "AnN": odd case - not print
        if re.search(r"[A-Z]{2}", s) and s.upper() == s and not re.search(r"[.?!]\W*$", s):
            continue                                        # "PO JOT", "MUSTIK": a sign in capitals
        long_ = [t for t in re.findall(r"[^\W\d_]+", s) if len(t) >= 3]
        if long_:
            r = sum(bool(words.known(t)) for t in long_) / len(long_)
            ok = r >= 0.6 or re.fullmatch(r"[-\s\"']*[A-Z][a-z]{2,}[!?,.]?[!?]?[\"']?", s)    # a name: "Ziva!"
        else:                                               # short words only: "Hi.", "- No!" - known and a sentence
            sh = re.findall(r"[^\W\d_]+", s)
            ok = bool(sh) and all(words.known(t) for t in sh) and bool(re.search(r"[.?!]\W*$", s))
        if not ok:
            continue
        ws = re.findall(r"[^\W\d_]+", s)
        if len(ws) >= 4 and not HEB.search(s) and sum(w[0].isupper() for w in ws) >= 0.8 * len(ws):
            continue
        out.append(s)
    if not out or len(out) > 2:
        return ""
    t = "\n".join(out)
    if not HEB.search(t):
        if not re.match(r"[-\s\"'¿¡]*(?:\.\.\.|…)?\s*[A-Z0-9]", t):
            return ""
        if len(re.findall(r"[^\W\d_]+", t)) == 1 and not re.search(r"[.?!…]\W*$", t):
            return ""
    return t


def samples(n, cues, fps, lo=0, hi=None):
    """Frames to read: 1/s inside cues, 4/s in the gaps (and the cue frame each one stands in)."""
    hi = n - 1 if hi is None else hi
    cov = np.zeros(n, bool)
    for c in cues:
        cov[max(0, c["a"]):min(n, c["b"] + 1)] = True
    # where each covered stretch ends: a step inside a cue never jumps over the gap after it - a gap under a second
    # (a cue lost for 11 frames over a white shirt, 00:44:15 of Bonjour Monsieur Shlomi) was never read
    run_end = np.zeros(n, np.int64); e = n - 1
    for i in range(n - 1, -1, -1):
        if not cov[i]:
            e = i - 1
        run_end[i] = e
    out, f = [], lo
    step_in, step_gap = max(1, int(round(fps))), max(1, int(round(fps / 4)))
    while f <= hi:
        out.append(f)
        f = min(f + step_in, int(run_end[f]) + 1) if cov[f] else f + step_gap
    return out, cov


def speech(video, n, fps, lo=0, hi=None):
    """Non-silent stretches of the sound, in frames: [(a, b)]."""
    try:
        r = subprocess.run([vio.FFMPEG, "-hide_banner", "-nostats", "-i", video, "-vn", "-af",
                            "silencedetect=noise=-32dB:d=0.35", "-f", "null", "-"], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", **vio.NOWIN)
    except Exception:
        return []
    starts = [float(x) for x in re.findall(r"silence_start: (-?[\d.]+)", r.stderr)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", r.stderr)]
    if not starts and not ends:
        return []
    out, t = [], 0.0
    for i, s in enumerate(starts):
        if s > t:
            out.append((int(t * fps), int(s * fps)))
        t = ends[i] if i < len(ends) else n / fps
    if t < n / fps:
        out.append((int(t * fps), n - 1))
    hi = n - 1 if hi is None else hi
    return [(max(a, lo), min(b, hi)) for a, b in out if b >= lo and a <= hi]


def _probe(video, info, frames, band, text_at, want, shown=None):
    """Walk the frames in the order given (consecutive, going up or down) while the band still shows `want`
    (sim >= 0.7); the last such frame. Reads by seeking near them (vio.run_from) - frames_at decoded the film
    from its start for every probe: the deep check of a feature film sat at 14,300 of 14,315 for over an hour."""
    if not frames:
        return None
    r, y0, y1 = band
    up = len(frames) < 2 or frames[1] > frames[0]
    lo, hi = min(frames), max(frames)

    def ok(fr, f=None):
        t, _ = text_at(fr, r, y0, y1)
        if shown is not None:
            shown(f, fr)
        return bool(t) and vote.sim(vote.key(t), vote.key(want)) >= 0.7
    last = None
    if up:
        for f, fr in vio.run_from(video, lo, hi - lo + 1, info):
            if not ok(fr, f):
                break
            last = f
    else:                                        # going back: read the stretch, then check from its end
        pics = list(vio.run_from(video, lo, hi - lo + 1, info))
        for f, fr in reversed(pics):
            if not ok(fr, f):
                break
            last = f
    return last


def settle(spans, cues, video, W, H, fps, n, bands, text_at, log=print, info=None, shown=None, found=None):
    """What the deep check found in the gaps, sorted out against the cues:
    - the same text past a cue's edge: read on frame by frame; under 3 frames more - nothing to fix (fades);
      more - the cue ends too early (or starts too late): 'time', with fix_a/fix_b,
      the exact frames found by reading frame by frame past the last sample (pale backgrounds: the scan
      lost a cue's last second at 00:21:28 and 00:43:48 of Bonjour Monsieur Shlomi);
    - text no cue has - a cue the scan missed: 'add', with its exact frames ("Why?", "Sorry.", "Yes." -
      white letters with a thin outline on a pale shirt / floor give the scan almost no ink)."""
    step = max(1, int(round(fps / 4)))
    live = sorted([c for c in cues if not c.get("deleted")], key=lambda c: c["a"])
    out = []
    ng = sum(1 for s in spans if s["why"] == "gap")
    if ng:
        log(f"בדיקה עמוקה: בודק {ng} מקומות פריים אחרי פריים")
    for s in spans:
        if s["why"] != "gap":
            out.append(s); continue
        band = bands.get(s["r"])
        same = [c for c in live if c.get("pos", "bottom") == s["pos"] and
                max(c["a"] - s["b"], s["a"] - c["b"]) <= 2 * fps and vote.sim(c["text"], s["text"]) >= 0.8]
        c = min(same, key=lambda c: max(c["a"] - s["b"], s["a"] - c["b"], 0)) if same else None
        prv = max([x["b"] for x in live if x["b"] < s["a"] and x is not c] or [-1])
        nxt = min([x["a"] for x in live if x["a"] > s["b"] and x is not c] or [n])
        far = int(2 * fps)                                       # how far to read on, frame by frame
        if c is not None:
            fa, fb = c["a"], c["b"]
            if s["b"] > c["b"]:
                e = _probe(video, info, list(range(s["b"] + 1, min(nxt - 2, s["b"] + far) + 1)), band, text_at, s["text"], shown)
                fb = min(nxt - 2, e if e is not None else s["b"])
            if s["a"] < c["a"]:
                e = _probe(video, info, list(range(s["a"] - 1, max(prv + 2, s["a"] - far) - 1, -1)), band, text_at, s["text"], shown)
                fa = max(prv + 2, e if e is not None else s["a"])
            if c["a"] - fa < 3 and fb - c["b"] < 3:
                continue                         # a frame or two at the edge (the samples fell there): nothing to fix
            s.update(why="time", cue=c["id"], fix_a=min(fa, c["a"]), fix_b=max(fb, c["b"]))
            if found:
                found(s["fix_b"] if s["fix_b"] > c["b"] else s["fix_a"], s["text"], "time")
        else:
            if band is None:
                out.append(s); continue
            e1 = _probe(video, info, list(range(s["a"] - 1, max(prv + 2, s["a"] - far) - 1, -1)), band, text_at, s["text"], shown)
            e2 = _probe(video, info, list(range(s["b"] + 1, min(nxt - 2, s["b"] + far) + 1)), band, text_at, s["text"], shown)
            fa = e1 if e1 is not None else s["a"]
            fb = e2 if e2 is not None else s["b"]
            s.update(why="add", fix_a=fa, fix_b=max(fb, fa + 2))
            if found:
                found(fa, s["text"], "add")
        out.append(s)
    na, nt = sum(s["why"] == "add" for s in out), sum(s["why"] == "time" for s in out)
    if na or nt:
        log(f"בדיקה עמוקה: {na} כתוביות שהסריקה פספסה נוספו, {nt} כתוביות הוארכו")
    return out


def bridge(spans, cues, video, fps, bands, regs, text_at, log=print, info=None, shown=None, found=None):
    """The same subtitle cut in two: two neighbouring cues (same place) with the same text and a gap of 4 frames to
    2 s between them. The gap's frames are read with nothing painted over - white letters over a white shirt look
    like dark print on a light sign to strip_graphics, which is why the scan and the deep check both lost them
    ("Which one, Abir or Adir?" at 00:44:15 of Bonjour Monsieur Shlomi, 11 frames). When the middle of the gap shows
    the same text, the first cue is lengthened up to the second ('time'); pipeline.tidy then joins them."""
    out = []
    done = {s.get("cue") for s in spans if s.get("why") == "time"}
    by_pos = {}
    for c in sorted(cues, key=lambda c: c["a"]):
        by_pos.setdefault(c.get("pos", "bottom"), []).append(c)
    reg_of = {r.get("pos", "bottom"): r["id"] for r in regs}
    for pos, row in by_pos.items():
        band = bands.get(reg_of.get(pos))
        if band is None:
            continue
        r, y0, y1 = band
        for c, nx in zip(row, row[1:]):
            gap = nx["a"] - c["b"] - 1
            if not (3 < gap <= 2 * fps) or c["id"] in done or not vote.key(c["text"]) or \
                    vote.sim(vote.key(c["text"]), vote.key(nx["text"])) < 0.92:
                continue
            mids = sorted({c["b"] + 1 + gap // 4, c["b"] + 1 + gap // 2, c["b"] + 1 + (3 * gap) // 4})
            # 1) the letters themselves: the subtitle's fill pixels in the gap match the last frame of the first cue
            #    and the first frame of the second (IoU >= 0.6) - no reader needed (Paddle read nothing there in the
            #    second run either; the fill stayed: IoU 0.96-0.97 across the 11 frames, 0.0 to the cue before)
            # 2) else the reader, with nothing painted over
            masks, reads = {}, []
            lo = max(150, int(r.get("v_fill", 235)) - 10)   # all three channels that bright: the fill, not a
                                                              # white shirt (max-channel caught 37% of the band)
            for f, fr in vio.run_from(video, c["b"], nx["a"] - c["b"] + 1, info):
                if f in (c["b"], nx["a"]) or f in mids:
                    g = fr[y0:y1].min(axis=2) if fr is not None and fr.ndim == 3 else (fr[y0:y1] if fr is not None else None)
                    masks[f] = None if g is None else g >= lo
                if f in mids:
                    t, _ = text_at(fr, r, y0, y1, raw=True)
                    reads.append(bool(t) and vote.sim(vote.key(t), vote.key(c["text"])) >= 0.8)
                    if shown is not None:
                        shown(f, fr)

            def iou(p, q):
                if p is None or q is None:
                    return 0.0
                u = int((p | q).sum())
                return (int((p & q).sum()) / u) if u else 0.0
            a0, b0 = masks.get(c["b"]), masks.get(nx["a"])
            area = a0.size if a0 is not None else 1
            same = a0 is not None and b0 is not None and 50 <= int(a0.sum()) <= 0.25 * area and \
                iou(a0, b0) >= 0.6 and all(iou(a0, masks.get(f)) >= 0.6 and iou(masks.get(f), b0) >= 0.6 for f in mids)
            if same or (reads and all(reads)):
                out.append({"a": c["b"] + 1, "b": nx["a"] - 1, "text": c["text"], "why": "time", "r": r["id"],
                            "pos": pos, "cue": c["id"], "fix_a": c["a"], "fix_b": nx["a"] - 2})
                if found:
                    found(c["b"] + 1, c["text"], "time")
    if out:
        log(f"בדיקה עמוקה: {len(out)} כתוביות שנחתכו לשתיים יאוחדו")
    return out


def check(video, info, regs, cues, d, eng, strip=None, inks=None, lang="auto", log=print, prog=None, rng=None,
          stop=None, n=None, show=None, state=None, save=None):
    """state/save: resume a check that stopped - state {"i": frames read, "hits": found so far}; save(state) is
    called after every frame (the caller keeps it to once a minute).
    show: the app's live view (pipeline.Live) - the frame being read, with a frame around text found,
    where the check is in the film, and every find as it comes (show.set(deep_finds=[...]))."""
    W, H = info["width"], info["height"]
    fps = info["fps_num"] / info["fps_den"]
    n = n or info.get("frames") or int(round(info["duration"] * fps))
    lo, hi = (rng or [0, n - 1])
    live = [c for c in cues if not c.get("deleted")]
    # sampling (and "speech with no cue") goes by the dialogue cues: a cue at the top is a sign, not the line spoken
    frames, cov = samples(n, [c for c in live if c.get("pos", "bottom") != "top"] or live, fps, lo, hi)
    log(f"בדיקה עמוקה: קורא {len(frames)} פריימים (פריים בשנייה בכתוביות, 4 בשנייה ברווחים)")
    by_frame = {}                                       # (position, frame) -> cue: a top cue says nothing of the bottom
    for c in live:
        for f in range(c["a"], c["b"] + 1):
            by_frame.setdefault((c.get("pos", "bottom"), f), c)
    bands = []
    for r in regs:
        y0, y1 = int(r["y0"] * H), int(r["y1"] * H)
        bands.append((r, y0, y1))
    i0 = int((state or {}).get("i", 0))
    hits = list((state or {}).get("hits") or [])
    if i0:
        log(f"בדיקה עמוקה: ממשיך מפריים {i0} מתוך {len(frames)}")
    crops_dir = os.path.join(d, "crops"); os.makedirs(crops_dir, exist_ok=True)

    last_boxes = []
    finds = []
    for h in hits:                                     # a resumed check shows what it found before
        if show is not None and not (finds and finds[-1]["text"] == h["text"]):
            finds.append({"f": h["f"], "text": h["text"], "why": h["why"]})
    if show is not None and finds:
        show.set(deep_finds=finds[-40:], deep_n=len(finds))

    def shown(f, fr, boxes=()):
        if show is not None:
            show.set(frame=f)
            show.frame(fr, boxes)

    def found(f, text, why):
        if show is not None:
            finds.append({"f": f, "text": text, "why": why})
            show.set(deep_finds=finds[-40:], deep_n=len(finds))

    def text_at(fr, r, y0, y1, raw=False):
        """The subtitle-like text in one band of one frame ("" when none) and the band picture.
        raw: nothing painted over as 'not a subtitle' (see bridge())."""
        crop = np.ascontiguousarray(fr[y0:y1])
        lines = eng.read(crop)
        if not lines:
            return "", crop
        th = r["text_h"] * H
        if strip is not None and inks is not None and not raw:
            cleaned, nd, only = strip(crop, inks(r, th), lines, cx=W / 2, W=W)
            if only:
                return "", crop
            if nd:
                lines = eng.read(cleaned)
        # subtitle-like lines only: letter height near the subtitles', across the middle of the picture
        lines = [ln for ln in lines if 0.45 * th <= ln["box"][3] - ln["box"][1] <= 1.8 * th
                 and ln["box"][0] <= W * 0.62 and ln["box"][2] >= W * 0.38]
        text = keep_text(vote.clean("\n".join(ln["text"] for ln in lines)))
        ok = bool(text and _read_ok(text))
        last_boxes[:] = [(ln["box"][0], ln["box"][1] + y0, ln["box"][2], ln["box"][3] + y0) for ln in lines] if ok else []
        return (text if ok else ""), crop

    for i, (f, fr) in enumerate(vio.frames_at(video, W, H, [(f, f) for f in frames[i0:]], fps=fps), start=i0):
        if stop and stop():
            break
        if save:
            save({"i": i, "hits": hits, "pct": round(i / max(1, len(frames)), 3)})
        if prog and i % 20 == 0:
            prog(i / max(1, len(frames)), i, len(frames))
        seen = []
        for r, y0, y1 in bands:
            text, crop = text_at(fr, r, y0, y1)
            seen += last_boxes
            if not text:
                continue
            c = by_frame.get((r.get("pos", "bottom"), f))
            if c is None:
                why = "gap"
            else:
                if lang == "he":
                    continue
                kc, kt = vote.key(c["text"]), vote.key(text)
                if kt in kc or vote.sim(kc, kt) >= 0.6:
                    continue
                extra = [ln for ln in text.split("\n") if vote.key(ln) and vote.key(ln) not in kc]
                if not extra or not any(_read_ok(x) for x in extra):
                    continue
                why = "diff"
            hits.append({"f": f, "text": text, "why": why, "r": r["id"], "pos": r.get("pos", "bottom"),
                         "crop": crop, "y0": y0, "cue": c["id"] if c else None})
            if not (hits[-2:-1] and hits[-2]["text"] == text):
                found(f, text, why)
        shown(f, fr, seen)
    # one entry per stretch: samples of the same kind and text close together
    spans = []
    for h in hits:
        p = spans[-1] if spans else None
        if p and p["why"] == h["why"] and p["r"] == h["r"] and h["f"] - p["b"] <= fps * 1.5 and \
                vote.sim(p["text"], h["text"]) >= 0.6:
            p["b"] = h["f"]
            continue
        spans.append({"a": h["f"], "b": h["f"], "text": h["text"], "why": h["why"], "r": h["r"], "pos": h["pos"],
                      "cue": h["cue"], "_crop": h["crop"]})
    spans = settle(spans, live, video, W, H, fps, n, {r["id"]: (r, y0, y1) for r, y0, y1 in bands}, text_at, log,
                   info=dict(info, width=W, height=H, fps=fps), shown=shown, found=found)
    spans += bridge(spans, live, video, fps, {r["id"]: (r, y0, y1) for r, y0, y1 in bands}, regs, text_at, log,
                    info=dict(info, width=W, height=H, fps=fps), shown=shown, found=found)
    # the sound: someone speaks and no cue, no text found either
    taken = np.zeros(n, bool)
    for s in spans:
        taken[s["a"]:s["b"] + 1] = True
    for a, b in speech(video, n, fps, lo, hi):
        if not (0.4 * fps <= b - a <= 8 * fps):
            continue
        if cov[a:b + 1].mean() > 0.2 or taken[a:b + 1].any():
            continue
        spans.append({"a": a, "b": b, "text": "", "why": "speech", "r": regs[0]["id"] if regs else "bottom",
                      "pos": "bottom", "cue": None})
    spans.sort(key=lambda s: s["a"])
    for k, s in enumerate(spans):
        s["id"] = k + 1
        if s["why"] in ("gap", "diff"):
            s["b"] = min(n - 1, s["b"] + int(fps / 4))
        cr = s.pop("_crop", None)
        if cr is not None:
            h_, w_ = cr.shape[:2]
            sc = min(1.0, 900 / w_)
            cv2.imwrite(os.path.join(crops_dir, f"miss{s['id']}.jpg"), cv2.resize(cr, None, fx=sc, fy=sc),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
            s["img"] = f"miss{s['id']}.jpg"
    nt = sum(1 for s in spans if s["why"] in ("gap", "diff"))
    ns = sum(1 for s in spans if s["why"] == "speech")
    log(f"בדיקה עמוקה: {nt} מקומות שאולי פוספס בהם טקסט, {ns} עם דיבור בלי כתובית")
    return spans
