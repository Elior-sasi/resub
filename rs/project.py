"""A project = one video: %LOCALAPPDATA%/Resub/projects/<name>-<hash>/
project.json (video, info, regions, settings used), cues.json (the subtitles), crops/ (cue pictures)."""
import os, json, hashlib, re, time
from . import vio


def root():
    base = os.environ.get("RS_HOME") or os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~/.cache"), "Resub")
    d = os.path.join(base, "projects")
    os.makedirs(d, exist_ok=True)
    return d


def dir_for(video):
    video = os.path.abspath(video)
    h = hashlib.sha1(video.lower().encode("utf-8")).hexdigest()[:10]
    name = re.sub(r"[^\w\-]+", "_", os.path.splitext(os.path.basename(video))[0])[:40]
    return os.path.join(root(), f"{name}-{h}")


def open_video(video):
    """Project folder for `video` (made the first time)."""
    d = dir_for(video)
    os.makedirs(os.path.join(d, "crops"), exist_ok=True)
    pj = os.path.join(d, "project.json")
    p = vio.load_json(pj)
    if not p or p.get("video") != os.path.abspath(video):
        info = vio.probe(video)
        p = {"video": os.path.abspath(video), "info": info, "created": time.time(), "regions": None}
        vio.save_json(pj, p)
    p["opened"] = time.time()
    vio.save_json(pj, p)
    return d


def load(d):
    return vio.load_json(os.path.join(d, "project.json"), {})


def save(d, p):
    vio.save_json(os.path.join(d, "project.json"), p)


def cues(d):
    return vio.load_json(os.path.join(d, "cues.json"), {"cues": []})


def save_cues(d, data):
    tmp = os.path.join(d, "cues.json.tmp")
    vio.save_json(tmp, data)
    os.replace(tmp, os.path.join(d, "cues.json"))


def recent(n=12):
    out = []
    for name in os.listdir(root()):
        p = vio.load_json(os.path.join(root(), name, "project.json"))
        if not p:
            continue
        c = vio.load_json(os.path.join(root(), name, "cues.json"), {"cues": []})
        lv = [x for x in c.get("cues", []) if not x.get("deleted")]
        out.append({"dir": os.path.join(root(), name), "video": p.get("video"), "t": p.get("opened", 0),
                    "n": len(lv), "rv": sum(1 for x in lv if x.get("review") and not x.get("checked")),
                    "made": c.get("made", 0), "exists": os.path.exists(p.get("video") or "")})
    out.sort(key=lambda r: -r["t"])
    return out[:n]


def timing(d):
    """(a, b) frames -> (start, end) seconds. Variable frame rate videos use each frame's real time
    (measured once and kept in the project)."""
    pj = load(d)
    info = pj["info"]
    fps = info["fps_num"] / info["fps_den"]
    if "vfr" not in pj:
        ts = vio.frame_times(pj["video"], fps)
        pj["vfr"] = ts is not None
        if ts:
            vio.save_json(os.path.join(d, "times.json"), ts)
        save(d, pj)
    ts = vio.load_json(os.path.join(d, "times.json")) if pj["vfr"] else None
    if not ts:
        return lambda a, b: (round(a / fps, 3), round((b + 1) / fps, 3))
    step = (ts[-1] - ts[0]) / max(1, len(ts) - 1)

    def f(a, b):
        a = min(max(0, a), len(ts) - 1)
        e = ts[b + 1] if b + 1 < len(ts) else ts[-1] + step
        return round(ts[a], 3), round(e, 3)
    return f


def retime(d, cues):
    """Times from frame numbers (after edits in the app, before writing the SRT)."""
    tm = timing(d)
    for c in cues:
        if "a" in c and "b" in c:
            c["start"], c["end"] = tm(c["a"], c["b"])
    return cues


def frame_times(d):
    """Each frame's real time for variable frame rate videos, else None (frame / fps is exact)."""
    timing(d)
    return vio.load_json(os.path.join(d, "times.json")) if load(d).get("vfr") else None
