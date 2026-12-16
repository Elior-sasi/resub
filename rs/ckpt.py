"""Resume a run that stopped (the computer restarted, the window closed, the user cancelled).

The run saves where it is to <project>/resume.pkl: after the scan, every minute or so while reading, while the deep
check reads and while Claude checks, and once each step ends. The next run of the same video with the same settings
starts from there. A finished run deletes the file."""
import os, time, pickle, hashlib, json

NAME = "resume.pkl"
VERSION = 1
# settings that change what a step makes: a resume with other values would mix two runs
# (Claude's settings are not here: its step runs on whatever the cues are by then)
KEYS = ("lang", "sens", "min_frames", "colour_filter", "picks", "vote", "quality", "paddle", "tesseract", "surya",
        "graphics", "deep_check", "lang_filter")

STEPS = {"scan": "אחרי הסריקה", "read": "באמצע הקריאה", "read_done": "אחרי הקריאה", "deep": "באמצע הבדיקה העמוקה",
         "deep_done": "אחרי הבדיקה העמוקה", "claude": "באמצע הבדיקה של Claude"}


def key(p, s):
    """What a saved state must match: the video file, the settings that matter, the range, regions drawn by hand."""
    v = p.get("video") or ""
    try:
        st = os.stat(v); vid = [v.lower(), st.st_size, int(st.st_mtime)]
    except OSError:
        vid = [v.lower()]
    parts = {"v": vid, "s": {k: s.get(k) for k in KEYS}, "range": p.get("range"),
             "regs": p.get("regions") if p.get("regions_locked") else None, "ver": VERSION}
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def path(d):
    return os.path.join(d, NAME)


def save(d, k, step, **data):
    tmp = path(d) + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump({"key": k, "step": step, "time": time.time(), "data": data}, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path(d))


def load(d, k=None):
    """The saved state, or None (none, unreadable, or made with another video / other settings when k is given)."""
    try:
        with open(path(d), "rb") as f:
            st = pickle.load(f)
    except Exception:
        return None
    if not isinstance(st, dict) or st.get("step") not in STEPS:
        return None
    if k is not None and st.get("key") != k:
        return None
    return st


def info(d, k=None):
    """For the page: where the stopped run got to (no data)."""
    st = load(d, k)
    if not st:
        return None
    return {"step": st["step"], "label": STEPS[st["step"]], "time": st["time"], "pct": st["data"].get("pct")}


def clear(d):
    for n in (path(d), path(d) + ".tmp"):
        try:
            os.remove(n)
        except OSError:
            pass


class Every:
    """Call fn at most once every `sec` seconds (fn(force=True) always runs)."""
    def __init__(self, fn, sec=None):
        self.fn, self.t = fn, time.time()
        self.sec = float(os.environ.get("RS_CKPT_SEC", 60)) if sec is None else sec

    def __call__(self, *a, force=False, **k):
        if force or time.time() - self.t >= self.sec:
            self.t = time.time()
            self.fn(*a, **k)
