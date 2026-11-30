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
        out.append({"dir": os.path.join(root(), name), "video": p.get("video"), "t": p.get("opened", 0),
                    "n": len(c.get("cues", [])), "exists": os.path.exists(p.get("video") or "")})
    out.sort(key=lambda r: -r["t"])
    return out[:n]
