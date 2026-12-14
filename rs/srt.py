"""SRT out (and in, to compare or keep editing)."""
import os, re
from . import style

RLM = "‏"
HE = re.compile(r"[֐-׿]")


def ts(sec):
    ms = int(round(max(0.0, sec) * 1000))
    h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def dominant_colour(cues):
    from collections import Counter
    cnt = Counter()
    for c in cues:
        hx = c.get("color")
        cnt["white" if style.is_white(hx) else hx[:5] if hx else "white"] += 1
    return cnt.most_common(1)[0][0] if cnt else "white"


def render(cues, tags=True, colour="minority", rtl_marks=False):
    """cues sorted by time. colour: "always" | "minority" (only colours that differ from most cues) | "off"."""
    dom = dominant_colour(cues)
    out = []
    n = 0
    for c in sorted(cues, key=lambda c: (c["start"], c.get("pos") != "top")):
        text = (c.get("text") or "").strip()
        if not text or c.get("deleted"):
            continue
        lines = text.split("\n")
        if rtl_marks:
            lines = [RLM + ln if HE.search(ln) else ln for ln in lines]
        body = "\n".join(lines)
        if tags:
            hx = c.get("color")
            want = colour == "always" and hx and not style.is_white(hx) or \
                colour == "minority" and hx and not style.is_white(hx) and hx[:5] != dom
            if c.get("italic"):
                body = "<i>" + body.replace("\n", "</i>\n<i>") + "</i>"
            if want:
                body = f'<font color="{hx}">{body}</font>'
            if c.get("pos") == "top":
                body = "{\\an8}" + body
        n += 1
        out.append(f"{n}\n{ts(c['start'])} --> {ts(c['end'])}\n{body}\n")
    return "\n".join(out)


def write(path, cues, **kw):
    with open(path, "w", encoding="utf-8-sig", newline="\r\n") as f:
        f.write(render(cues, **kw))
    return path


def out_path(video, suffix="", overwrite=True):
    base = os.path.splitext(video)[0]
    p = base + (("." + suffix) if suffix else "") + ".srt"
    if not overwrite and os.path.exists(p):
        k = 2
        while os.path.exists(f"{base}.resub{'' if k == 2 else k}.srt"):
            k += 1
        p = f"{base}.resub{'' if k == 2 else k}.srt"
    return p


def parse(path):
    """Read an SRT (any of the usual encodings) -> [{start, end, text}]."""
    raw = open(path, "rb").read()
    for enc in ("utf-8-sig", "cp1255", "latin-1"):
        try:
            s = raw.decode(enc); break
        except UnicodeDecodeError:
            continue
    out = []
    for blk in re.split(r"\r?\n\s*\r?\n", s.strip()):
        ls = blk.strip().splitlines()
        i = next((k for k, l in enumerate(ls) if "-->" in l), None)
        if i is None:
            continue
        a, b = [x.strip() for x in ls[i].split("-->")[:2]]

        def sec(t):
            t = t.split()[0].replace(".", ",")
            h, m, rest = t.split(":"); s_, ms = (rest.split(",") + ["0"])[:2]
            return int(h) * 3600 + int(m) * 60 + int(s_) + int(ms.ljust(3, "0")[:3]) / 1000
        out.append({"start": sec(a), "end": sec(b), "text": "\n".join(ls[i + 1:])})
    return out


def _ass_ts(sec):
    cs = int(round(max(0.0, sec) * 100))
    h, cs = divmod(cs, 360000); m, cs = divmod(cs, 6000); s_, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s_:02d}.{cs:02d}"


def _ass_col(hx):
    hx = (hx or "#ffffff").lstrip("#")
    return f"&H00{hx[4:6]}{hx[2:4]}{hx[0:2]}&".upper()


def render_ass(cues, st, info):
    """ASS that looks like the original: the font found by the print-check, its size, colour, outline and
    margin; top cues at the top, italic and other colours kept."""
    W, H = info["width"], info["height"]
    st = st or {}
    fam = st.get("family") or "Arial"
    size = st.get("size") or round(H * 0.055)
    out = ["[Script Info]", "; made by Resub", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}",
           "WrapStyle: 2", "ScaledBorderAndShadow: yes", "",
           "[V4+ Styles]",
           "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
           "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
           f"Style: Default,{fam},{size:g},{_ass_col(st.get('colour'))},&H000000FF&,&H00000000&,&H80000000&,"
           f"{-1 if st.get('bold') else 0},0,0,0,100,100,0,0,1,{st.get('outline', 2):g},0,2,40,40,{st.get('margin_v', round(H * 0.05))},1",
           "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
    base = (st.get("colour") or "#ffffff")[:5]
    for c in sorted(cues, key=lambda c: c["start"]):
        t = (c.get("text") or "").strip()
        if not t or c.get("deleted"):
            continue
        tags = ""
        if c.get("pos") == "top":
            tags += "\\an8"
        if c.get("italic"):
            tags += "\\i1"
        if c.get("color") and not style.is_white(c["color"]) and c["color"][:5] != base:
            tags += "\\c" + _ass_col(c["color"])
        body = ("{" + tags + "}" if tags else "") + t.replace("\n", "\\N")
        out.append(f"Dialogue: 0,{_ass_ts(c['start'])},{_ass_ts(c['end'])},Default,,0,0,0,,{body}")
    return "\n".join(out) + "\n"


def write_ass(path, cues, st, info):
    with open(path, "w", encoding="utf-8-sig", newline="\r\n") as f:
        f.write(render_ass(cues, st, info))
    return path
