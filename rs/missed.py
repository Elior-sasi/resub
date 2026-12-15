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
    t = text.strip()
    return bool(re.search(r"[^\W\d_]{3,}", t) or re.search(r"[֐-׿؀-ۿ぀-鿿]{2,}", t))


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
    out, f = [], lo
    step_in, step_gap = max(1, int(round(fps))), max(1, int(round(fps / 4)))
    while f <= hi:
        out.append(f)
        f += step_in if cov[f] else step_gap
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


def check(video, info, regs, cues, d, eng, strip=None, inks=None, lang="auto", log=print, prog=None, rng=None,
          stop=None, n=None):
    W, H = info["width"], info["height"]
    fps = info["fps_num"] / info["fps_den"]
    n = n or info.get("frames") or int(round(info["duration"] * fps))
    lo, hi = (rng or [0, n - 1])
    live = [c for c in cues if not c.get("deleted")]
    frames, cov = samples(n, live, fps, lo, hi)
    log(f"בדיקה עמוקה: קורא {len(frames)} פריימים (פריים בשנייה בכתוביות, 4 בשנייה ברווחים)")
    by_frame = {}
    for c in live:
        for f in range(c["a"], c["b"] + 1):
            by_frame.setdefault(f, c)
    bands = []
    for r in regs:
        y0, y1 = int(r["y0"] * H), int(r["y1"] * H)
        bands.append((r, y0, y1))
    hits = []
    crops_dir = os.path.join(d, "crops"); os.makedirs(crops_dir, exist_ok=True)
    for i, (f, fr) in enumerate(vio.frames_at(video, W, H, [(f, f) for f in frames], fps=fps)):
        if stop and stop():
            break
        if prog and i % 20 == 0:
            prog(i / max(1, len(frames)), i, len(frames))
        for r, y0, y1 in bands:
            crop = np.ascontiguousarray(fr[y0:y1])
            lines = eng.read(crop)
            if not lines:
                continue
            th = r["text_h"] * H
            if strip is not None and inks is not None:
                cleaned, nd, only = strip(crop, inks(r, th), lines, cx=W / 2, W=W)
                if only:
                    continue
                if nd:
                    lines = eng.read(cleaned)
            # subtitle-like lines only: letter height near the subtitles', across the middle of the picture
            lines = [ln for ln in lines if 0.45 * th <= ln["box"][3] - ln["box"][1] <= 1.8 * th
                     and ln["box"][0] <= W * 0.62 and ln["box"][2] >= W * 0.38]
            text = keep_text(vote.clean("\n".join(ln["text"] for ln in lines)))
            if not text or not _read_ok(text):
                continue
            c = by_frame.get(f)
            if c is None:
                why = "gap"
            else:
                if lang == "he" or c.get("pos") != r.get("pos", "bottom"):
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
        if s["why"] != "speech":
            s["b"] = min(n - 1, s["b"] + int(fps / 4))
        cr = s.pop("_crop", None)
        if cr is not None:
            h_, w_ = cr.shape[:2]
            sc = min(1.0, 900 / w_)
            cv2.imwrite(os.path.join(crops_dir, f"miss{s['id']}.jpg"), cv2.resize(cr, None, fx=sc, fy=sc),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
            s["img"] = f"miss{s['id']}.jpg"
    nt = sum(1 for s in spans if s["why"] != "speech")
    log(f"בדיקה עמוקה: {nt} מקומות שאולי פוספס בהם טקסט, {len(spans) - nt} עם דיבור בלי כתובית")
    return spans
