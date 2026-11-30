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
