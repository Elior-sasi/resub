"""Print-check: when the engines disagree, each reading is printed in the subtitles' own typeface and size
and laid over the letters found in the picture - the reading that covers them best wins.

1. calibrate(): on cues everyone agreed on, find which installed font draws them most like the picture
   (and the font size, outline and margins - the style for the ASS export).
2. refine(): for cues with competing readings, print every reading line by line, stretch it onto the line's
   box in the picture, and measure the overlap (1 px of slack). A clearly better fit changes the text."""
import os, re, json
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, features
from . import vio, vote, words, style as stylemod

HE = re.compile(r"[\u0590-\u05ff]")
AR = re.compile(r"[\u0600-\u06ff]")
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
RAQM = features.check("raqm")

WIN = r"C:\Windows\Fonts"
FONTS = {   # file names, in order of how common they are in subtitles
    "latin": ["arial.ttf", "arialbd.ttf", "tahoma.ttf", "tahomabd.ttf", "segoeui.ttf", "segoeuib.ttf", "verdana.ttf",
              "verdanab.ttf", "calibri.ttf", "calibrib.ttf", "trebuc.ttf", "trebucbd.ttf", "times.ttf", "timesbd.ttf",
              "georgia.ttf", "georgiab.ttf",
              "LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf", "DejaVuSans.ttf", "DejaVuSans-Bold.ttf",
              "LiberationSerif-Regular.ttf", "LiberationSerif-Bold.ttf"],
    "he": ["arial.ttf", "arialbd.ttf", "tahoma.ttf", "tahomabd.ttf", "segoeui.ttf", "segoeuib.ttf", "david.ttf",
           "davidbd.ttf", "frank.ttf", "times.ttf", "timesbd.ttf", "calibri.ttf", "calibrib.ttf",
           "LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf", "DejaVuSans.ttf", "DejaVuSans-Bold.ttf"],
    "cjk": ["YuGothM.ttc", "YuGothB.ttc", "msgothic.ttc", "meiryo.ttc", "meiryob.ttc", "msyh.ttc", "msyhbd.ttc",
            "malgun.ttf", "malgunbd.ttf", "NotoSansCJK-Regular.ttc", "NotoSansCJK-Bold.ttc"],
}
DIRS = [WIN, os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "Windows", "Fonts"),
        "/usr/share/fonts/truetype/liberation", "/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/opentype/noto",
        "/usr/share/fonts/truetype/msttcorefonts"]


def script(text):
    if CJK.search(text):
        return "cjk"
    if HE.search(text):
        return "he"
    return "latin"


SAMPLES = {"latin": "aeRgW", "he": "אבגשת", "cjk": "の日本語字"}


def has_glyphs(path, sc):
    """The font really draws this script (not empty boxes)."""
    try:
        f = ImageFont.truetype(path, 40)

        def pic(ch):
            im = Image.new("L", (64, 64), 0)
            ImageDraw.Draw(im).text((8, 4), ch, font=f, fill=255)
            return np.array(im)
        tofu = pic("\U0010FFFF")
        for ch in SAMPLES[sc]:
            a = pic(ch)
            if not a.any() or np.array_equal(a, tofu):
                return False
        return True
    except Exception:
        return False


def candidates(sc):
    out = []
    for n in FONTS[sc]:
        for d in DIRS:
            p = os.path.join(d, n)
            if d and os.path.exists(p):
                if has_glyphs(p, sc):
                    out.append(p)
                break
    return out


_F = {}


def font(path, size):
    k = (path, size)
    if k not in _F:
        kw = {"layout_engine": ImageFont.Layout.RAQM} if RAQM else {}
        _F[k] = ImageFont.truetype(path, size, **kw)
    return _F[k]


def visual(line):
    """Without raqm (the Windows Pillow) Hebrew/Arabic would be drawn backwards: reorder first."""
    if RAQM or not (HE.search(line) or AR.search(line)):
        return line
    from bidi.algorithm import get_display
    return get_display(line)


def draw_line(text, path, size=96, italic=False):
    """The line as letters (bool), cropped to the ink."""
    f = font(path, size)
    t = visual(text)
    l, tp, r, b = f.getbbox(t)
    w, h = max(1, r - l + 8), max(1, b - tp + 8)
    im = Image.new("L", (w + int(0.3 * h), h), 0)
    ImageDraw.Draw(im).text((4 - l, 4 - tp), t, font=f, fill=255)
    a = np.array(im)
    if italic:
        sh = 0.2
        M = np.float32([[1, -sh, sh * h], [0, 1, 0]])
        a = cv2.warpAffine(a, M, (a.shape[1], h))
    m = a > 127
    ys, xs = np.nonzero(m)
    if not len(ys):
        return None
    return m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def lines_of(mask):
    """Rows of letters in the picture's mask: [(y0, y1, x0, x1)] top to bottom."""
    prof = mask.sum(axis=1)
    rows = np.nonzero(prof > max(1, 0.04 * prof.max()))[0]
    if not len(rows):
        return []
    bands, s, prev = [], rows[0], rows[0]
    gap = max(2, int(0.12 * len(rows)))
    for y in rows[1:]:
        if y - prev > gap:
            bands.append((s, prev)); s = y
        prev = y
    bands.append((s, prev))
    out = []
    H = max(b - a for a, b in bands) + 1
    for a, b in bands:
        if b - a + 1 < 0.3 * H:               # a dot or a dash on its own: belongs to a line next to it
            continue
        cols = np.nonzero(mask[a:b + 1].any(axis=0))[0]
        out.append((int(a), int(b) + 1, int(cols.min()), int(cols.max()) + 1))
    return out


K3 = np.ones((3, 3), np.uint8)


def _fit(a, b):
    """Overlap of two masks of the same size, 1 px of slack: 1 = same letters."""
    sa, sb = int(a.sum()), int(b.sum())
    if sa + sb == 0:
        return 0.0
    da = cv2.dilate(a.astype(np.uint8), K3).astype(bool); db = cv2.dilate(b.astype(np.uint8), K3).astype(bool)
    return float((a & db).sum() + (b & da).sum()) / (sa + sb)


def _place(m, blur, rmask, band):
    """Where the printed line sits best over the band (template match), as pixel coords in m."""
    y0, y1, x0, x1 = band
    H, W = m.shape
    h, w = rmask.shape
    pad = max(6, h // 3)
    Y0, Y1 = max(0, y0 - pad), min(H, y1 + pad); X0, X1 = max(0, x0 - pad), min(W, x1 + pad)
    region = blur[Y0:Y1, X0:X1]
    if region.shape[0] < h or region.shape[1] < w:
        return None
    t = cv2.GaussianBlur(rmask.astype(np.float32), (0, 0), 1.5)
    res = cv2.matchTemplate(region, t, cv2.TM_CCORR_NORMED)
    _, _, _, (bx, by) = cv2.minMaxLoc(res)
    return Y0 + by, X0 + bx


def score(text, mask, path, size, italic=False, scales=(0.94, 0.97, 1.0, 1.03, 1.06)):
    """How far `text` printed in font `path` at `size` px lies from the letters in `mask`: mean distance
    in px both ways (printed pixels to the picture's letters and back), best placement and letter spacing.
    Lower is better; inf when it cannot be laid over."""
    tl = [t for t in (text or "").split("\n") if t.strip()]
    bands = lines_of(mask)
    if not tl or len(bands) != len(tl):
        return float("inf")
    dm = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)
    blur = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.5)
    H, W = mask.shape
    tot = 0.0
    for band, t in zip(bands, tl):
        d0 = draw_line(t, path, max(6, int(round(size))), italic)
        if d0 is None:
            return float("inf")
        y0, y1, x0, x1 = band
        best = float("inf")
        for sx in scales:
            rm = cv2.resize(d0.astype(np.uint8) * 255, (max(1, int(d0.shape[1] * sx)), d0.shape[0])) > 100
            at = _place(mask, blur, rm, band)
            if at is None:
                continue
            oy, ox = at
            ys, xs = np.nonzero(rm)
            Y, X = ys + oy, xs + ox
            ok = (Y >= 0) & (Y < H) & (X >= 0) & (X < W)
            if ok.sum() < 0.9 * len(Y):
                continue
            a = float(dm[Y[ok], X[ok]].mean())
            pm = np.zeros_like(mask); pm[Y[ok], X[ok]] = True
            dr = cv2.distanceTransform((~pm).astype(np.uint8), cv2.DIST_L2, 3)
            sub = mask[y0:y1, x0:x1]
            bb = float(dr[y0:y1, x0:x1][sub].mean()) if sub.any() else 9.0
            best = min(best, a + bb)
        tot += best
    return tot / len(tl)


def size_for(text, mask, path):
    """Font size that makes the printed lines as tall as the picture's lines."""
    bands = lines_of(mask)
    tl = [t for t in text.split("\n") if t.strip()]
    if len(bands) != len(tl):
        return None
    s = []
    for (y0, y1, _, _), t in zip(bands, tl):
        dl = draw_line(t, path, 100)
        if dl is not None and dl.shape[0] > 0:
            s.append(100 * (y1 - y0) / dl.shape[0])
    return float(np.median(s)) if s else None


def _mask(d, c):
    p = os.path.join(d, "crops", "m" + c["img"][1:].replace(".jpg", ".png"))
    if not os.path.exists(p):
        return None
    m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    return None if m is None else m > 127


def calibrate(d, cues, info, log=print):
    """The font that draws the agreed cues most like the picture, and the style for ASS."""
    good = [c for c in cues if not c.get("deleted") and c.get("conf", 0) >= 0.8 and not c.get("review")
            and c.get("img") and len(vote.key(c["text"])) >= 4]
    good.sort(key=lambda c: -c["conf"])
    by_script = {}
    for c in good:
        by_script.setdefault(script(c["text"]), []).append(c)
    if not by_script:
        return None
    sc = max(by_script, key=lambda k: len(by_script[k]))
    sample = [(c, _mask(d, c)) for c in by_script[sc][:12]]
    sample = [(c, m) for c, m in sample if m is not None]
    fonts = candidates(sc)
    if not sample or not fonts:
        return None
    sample = sample[:8]
    best, bs = None, float("inf")
    ranked = []
    for p in fonts:
        try:
            vals = []
            for c, m in sample:
                sz = size_for(c["text"], m, p)
                if sz:
                    vals.append(score(c["text"], m, p, sz, c.get("italic"), scales=(0.97, 1.0, 1.03)))
            vals = [v for v in vals if v != float("inf")]
            s = float(np.mean(vals)) if len(vals) >= max(1, len(sample) // 2) else float("inf")
        except Exception:
            continue
        ranked.append((s, p))
        if s < bs:
            bs, best = s, p
    if not best or bs == float("inf"):
        return None
    st = {"font": best, "family": font(best, 40).getname()[0], "bold": "bold" in font(best, 40).getname()[1].lower()
          or best.lower().endswith(("bd.ttf", "b.ttf", "bold.ttf", "b.ttc")), "fit": round(bs, 2), "script": sc}
    # font size: the printed line stretched onto the picture's line
    sizes, outlines, margins = [], [], []
    for c, m in sample:
        bands = lines_of(m)
        tl = [t for t in c["text"].split("\n") if t.strip()]
        if len(bands) != len(tl):
            continue
        for (y0, y1, _, _), t in zip(bands, tl):
            dl = draw_line(t, best, 100)
            if dl is not None and dl.shape[0] > 0:
                sizes.append(100 * (y1 - y0) / dl.shape[0])
        img = cv2.imread(os.path.join(d, "crops", c["img"]))
        if img is not None and img.shape[:2] == m.shape:
            v = img.max(axis=2)
            dist = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 3)
            w = 0.0                               # the outline: how far out from the letters it stays dark
            for k in range(1, 13):
                ring = (dist > k - 1) & (dist <= k)
                if ring.sum() < 20 or (v[ring] < 70).mean() < 0.75:
                    break
                w = float(k)
            if w:
                outlines.append(w + 0.5)    # plus the soft edge
        if c.get("pos") == "bottom" and c.get("crop") and bands:
            margins.append(info["height"] - (c["crop"][1] + bands[-1][1]))
    st["ranked"] = [(round(s, 2), os.path.basename(p)) for s, p in sorted(ranked)[:4]]
    st["size"] = round(float(np.median(sizes)), 1) if sizes else round(info["height"] * 0.055, 1)
    st["outline"] = round(float(np.median(outlines)), 1) if outlines else 2.0
    st["margin_v"] = int(np.median(margins)) if margins else int(info["height"] * 0.05)
    from . import srt
    dom = srt.dominant_colour(cues)
    st["colour"] = "#ffffff" if dom == "white" else next((c["color"] for c in cues if c.get("color", "")[:5] == dom), "#ffffff")
    log(f"הסגנון של הכתוביות: {st['family']}{' Bold' if st['bold'] else ''}, גודל {st['size']:.0f}, "
        f"קו מתאר {st['outline']:.1f} (מרחק ממוצע {bs:.1f} פיקסלים)")
    return st


GOOD_FIT = 1.5      # px: below this the font found really is the subtitles' font


def refine(d, cues, st, log=print):
    """Cues with competing readings: the print-check picks. Returns how many changed.
    Only when the font found draws the agreed cues closely (fit <= GOOD_FIT) - a wrong font would mislead."""
    if not st:
        return 0
    if st.get("fit", 9) > GOOD_FIT:
        log(f"בדיקת הדפסה דולגה: לא נמצא פונט מספיק קרוב לכתוביות (מרחק {st.get('fit')} פיקסלים)")
        return 0
    changed = settled = 0
    for c in cues:
        if c.get("deleted"):
            continue
        texts = []
        for k in c.get("cands") or []:
            if k.get("engine") in ("claude", "render") or k["text"] in texts or not vote.key(k["text"]):
                continue
            texts.append(k["text"])
        if c["text"] not in texts:
            texts.insert(0, c["text"])
        if len(texts) < 2:
            continue
        if not c.get("review"):                  # only where the engines did not agree
            continue
        # a print cannot tell a comma from a dot: readings that differ only in punctuation/spaces are one
        seen, uniq = set(), []
        for t in texts:
            if vote.key(t) not in seen:
                seen.add(vote.key(t)); uniq.append(t)
        if c["text"] not in uniq:
            uniq = [c["text"]] + [t for t in uniq if vote.key(t) != vote.key(c["text"])]
        texts = uniq
        if len(texts) < 2:
            continue
        m = _mask(d, c)
        if m is None or script(c["text"]) != st.get("script", script(c["text"])):
            continue
        sz = st["size"]                          # one size for the whole video: a noisy line box can't mislead it
        sc = {t: score(t, m, st["font"], sz, c.get("italic")) for t in texts[:5]}
        if all(v == float("inf") for v in sc.values()):
            sz = size_for(c["text"], m, st["font"]) or sz
            sc = {t: score(t, m, st["font"], sz, c.get("italic")) for t in texts[:5]}
        sc = {t: v for t, v in sc.items() if v != float("inf")}
        if len(sc) < 2 or c["text"] not in sc:
            continue
        best = min(sc, key=sc.get)
        cur = sc[c["text"]]
        runner = min([v for t, v in sc.items() if t != best])
        c["cands"] = [k for k in c.get("cands") or [] if k.get("engine") != "render"] + \
            [{"engine": "render", "variant": "", "text": best, "conf": round(sc[best], 2),
              "votes": round((runner - sc[best]) / max(runner, 1e-6), 3)}]
        def real(t):                              # share of real words (None: cannot tell, e.g. Japanese)
            return words.ratio(t)
        rb, rc = real(best), real(c["text"])
        better_words = rb is None or rc is None or rb >= rc
        if best != c["text"] and cur - sc[best] >= max(0.15, 0.1 * cur) and vote.sim(best, c["text"]) >= 0.6 \
                and better_words:
            c["text"] = best; changed += 1
        # only a clean win on a reading made of real words takes a cue off the review list
        if best == c["text"] and (runner - sc[best]) >= max(0.2, 0.15 * runner) and (rb is None or rb == 1.0) \
                and sc[best] <= 1.0:
            c["review"] = False; c["conf"] = max(c.get("conf", 0), 0.8); settled += 1
    if changed or settled:
        log(f"בדיקת הדפסה: {changed} כתוביות תוקנו, {settled} כבר לא צריכות בדיקה")
    return changed
