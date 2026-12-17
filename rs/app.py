"""Resub app: a local web server + the window (pywebview). The page is rs/ui/index.html."""
import os, sys, json, time, threading, traceback, socket, webbrowser, subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs, unquote
import numpy as np, cv2
from . import vio, project

UI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui")
CFG_DIR = os.path.join(os.environ.get("APPDATA") or os.path.expanduser("~/.config"), "Resub")
CFG = os.path.join(CFG_DIR, "settings.json")
DEF = {"lang": "auto", "paddle": True, "surya": True, "vote": True, "quality": "auto", "sens": 0.5, "min_frames": 6,
       "gpu": True, "tags": True, "colour": "minority", "rtl_marks": False, "overwrite": False, "notify": True,
       "open_maximized": True, "ui_fs": 15, "theme": "dark", "auto_surya": False, "tesseract": False,
       "claude": False, "claude_all": False, "claude_key": "", "claude_model": "claude-sonnet-5-5", "colour_filter": True, "graphics": True, "lang_filter": True, "deep_check": True,
       "subkit_path": ""}
STATE = {"proj": None, "job": None, "log": [], "running": False, "error": None, "progress": None, "stage": "",
         "t0": 0, "t1": 0, "cancel": False, "cancelled": False, "done_n": 0}
RANGE = [0.0, 1.0]
WINDOW = None
LOCK = threading.Lock()
QUEUE_F = os.path.join(CFG_DIR, "queue.json")
# [{"path", "status", "msg", "srt"}] - kept on disk, so a restart (or an update) does not lose the list;
# one that was running when the app stopped waits again (the run itself goes on from its saved point, rs/ckpt.py)
QUEUE = [dict(q, status="waiting" if q.get("status") == "running" else q.get("status", "waiting"))
         for q in (vio.load_json(QUEUE_F, []) or []) if isinstance(q, dict) and q.get("path")]


def save_queue():
    try:
        os.makedirs(CFG_DIR, exist_ok=True)
        vio.save_json(QUEUE_F, QUEUE)
    except Exception:
        pass
PROXY = {}                       # proj dir -> {"state", "progress"}
ARGS = {}
LIVE = {}                        # the running job's live view (pipeline.Live fills it)


def settings():
    s = dict(DEF)
    s.update(vio.load_json(CFG, {}) or {})
    return s


def save_settings(s):
    os.makedirs(CFG_DIR, exist_ok=True)
    cur = vio.load_json(CFG, {}) or {}
    cur.update({k: v for k, v in s.items() if k in DEF})
    vio.save_json(CFG, cur)


def log(msg):
    STATE["log"].append(f"{time.strftime('%H:%M:%S')}  {msg}")
    STATE["log"] = STATE["log"][-400:]
    print(msg, flush=True)


class Cancelled(Exception):
    pass


def prog(x):
    if STATE["cancel"]:
        raise Cancelled()
    if x is None:
        return
    a, b = RANGE
    STATE["progress"] = round(a + (b - a) * min(1.0, max(0.0, float(x))), 4)


def stage(name, a, b):
    STATE["stage"] = name
    RANGE[:] = [a, b]
    prog(0)


def resume_info(d, p=None):
    """Where a stopped run of this project got to, if the current settings can go on from there (rs/ckpt.py)."""
    try:
        from . import ckpt, pipeline
        s = dict(pipeline.DEFAULTS, **{k: v for k, v in settings().items() if v is not None})
        return ckpt.info(d, ckpt.key(p or project.load(d), s))
    except Exception:
        return None


def P(*a):
    return os.path.join(STATE["proj"], *a)


# ------------------------------------------------------------------ jobs
def job_run():
    from . import pipeline
    pipeline.run(STATE["proj"], settings(), log=log, prog=prog, stage=stage, live=LIVE,
                 resume=bool(ARGS.get("resume", True)))


def job_reocr():
    from . import pipeline
    ids = ARGS.get("ids") or []
    stage("קורא שוב", 0, 1)
    n = pipeline.reocr(STATE["proj"], ids, settings(), log=log, prog=prog)
    log(f"{n} כתוביות נקראו שוב")


def job_queue():
    from . import pipeline, srt
    s = settings()
    todo = [q for q in QUEUE if q["status"] in ("waiting", "error")]
    for i, q in enumerate(todo):
        if STATE["cancel"]:
            raise Cancelled()
        q.update(status="running", msg="")
        save_queue()
        base = i / len(todo); span = 1 / len(todo)

        def st(name, a, b, q=q):
            q["msg"] = name
            stage(f"{i + 1} מתוך {len(todo)}: {name}", base + a * span, base + b * span)
        try:
            # the film being read is the open one: the page shows it like a run of its own (steps, the live frame,
            # cues as they come) - with no film open the steps all said "waiting" and the screen stayed empty
            d = open_video(q["path"])
            LIVE.clear()
            data = pipeline.run(d, s, log=log, prog=prog, stage=st, live=LIVE)
            out = srt.out_path(q["path"], overwrite=s["overwrite"])
            srt.write(out, data["cues"], tags=s["tags"], colour=s["colour"], rtl_marks=s["rtl_marks"])
            rv = sum(1 for c in data["cues"] if c["review"])
            q.update(status="done", srt=out, dir=d, msg=f"{len(data['cues'])} כתוביות" + (f", {rv} לבדיקה" if rv else ""))
            log(f"נשמר: {out}")
        except Cancelled:
            q.update(status="waiting", msg="בוטל")
            save_queue()
            raise
        except Exception as e:
            q.update(status="error", msg=str(e)[:200])
            log(f"שגיאה ב-{os.path.basename(q['path'])}: {e}")
            traceback.print_exc()
        save_queue()


UPDATE = {}


def job_update():
    from . import update
    stage("מוריד עדכון", 0, 1)
    update.apply(UPDATE["info"], "", progress=prog)
    log("העדכון מותקן - התוכנה תיפתח מחדש")
    time.sleep(1.5)
    os._exit(0)


def job_claude():
    from . import claude
    d = STATE["proj"]
    stage("Claude בודק", 0, 1)
    s = settings()
    if not s.get("claude_key"):
        raise RuntimeError("אין מפתח API של Claude - הוסף אותו בהעדפות > מנועים")
    with LOCK:
        data = project.cues(d)
    try:
        claude.check(d, data["cues"], s, log=log, prog=prog, only=ARGS.get("ids"))
        data["claude_error"] = None
    except Exception as e:
        data["claude_error"] = str(e)
        with LOCK:
            project.save_cues(d, data)
        raise
    with LOCK:
        project.save_cues(d, data)


JOBS = {"claude": job_claude, "run": job_run, "reocr": job_reocr, "queue": job_queue, "update": job_update}
JOB_HE = {"claude": "Claude בודק", "run": "זיהוי כתוביות", "reocr": "קריאה חוזרת", "queue": "תור עבודה", "update": "עדכון"}


def start(name, **args):
    if STATE["running"]:
        return False
    ARGS.clear(); ARGS.update(args)
    LIVE.clear()
    STATE.update(running=True, job=name, error=None, progress=0.0, stage="", t0=time.time(), cancel=False, cancelled=False)
    RANGE[:] = [0.0, 1.0]

    def run():
        try:
            JOBS[name]()
        except Cancelled:
            STATE["cancelled"] = True
            log("בוטל.")
        except Exception as e:
            STATE["error"] = str(e)
            log("שגיאה: " + str(e))
            traceback.print_exc()
        finally:
            STATE["t1"] = time.time()
            STATE["running"] = False
            STATE["progress"] = None
            STATE["done_n"] += 1
            if name != "update":
                try:
                    from . import notify
                    last = STATE["log"][-1][10:].strip() if STATE["log"] else ""
                    notify.job_ended(JOB_HE.get(name, name), STATE["t1"] - STATE["t0"], STATE["error"],
                                     STATE["cancelled"], settings().get("notify", True), extra=last)
                except Exception:
                    pass
    threading.Thread(target=run, daemon=True).start()
    return True


# ------------------------------------------------------------------ video for the player
PLAYABLE_V = {"h264", "vp8", "vp9", "av1"}
PLAYABLE_A = {"aac", "mp3", "opus", "vorbis", None}
PLAYABLE_EXT = {".mp4", ".m4v", ".mov", ".webm"}


def _audio_codec(path):
    try:
        out = subprocess.run([vio.FFPROBE, "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_name",
                              "-of", "csv=p=0", path], capture_output=True, text=True, encoding="utf-8", errors="replace", **vio.NOWIN).stdout.strip()
        return out or None
    except Exception:
        return None


def needs_proxy(d):
    p = project.load(d)
    v = p["video"]
    if p.get("playable") is None:
        ok = os.path.splitext(v)[1].lower() in PLAYABLE_EXT and p["info"].get("codec") in PLAYABLE_V and _audio_codec(v) in PLAYABLE_A
        p["playable"] = ok; project.save(d, p)
    return not p["playable"]


def play_path(d):
    p = project.load(d)
    if not needs_proxy(d):
        return p["video"]
    px = os.path.join(d, "proxy.mp4")
    return px if os.path.exists(px) else None


def make_proxy(d):
    """A copy the player can play (H.264 + AAC, at most 1280 wide), made next to the work. Frame times kept."""
    if PROXY.get(d, {}).get("state") == "running":
        return
    p = project.load(d); info = p["info"]
    PROXY[d] = {"state": "running", "progress": 0.0}

    def go():
        out = os.path.join(d, "proxy.mp4"); tmp = out + ".part.mp4"
        w = min(1280, info["width"]) // 2 * 2
        cmd = [vio.FFMPEG, "-v", "error", "-y", "-progress", "pipe:1", "-i", p["video"], "-map", "0:v:0", "-map", "0:a:0?",
               "-vf", f"scale={w}:-2", "-fps_mode", "passthrough", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
               "-g", "24", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-ac", "2", "-movflags", "+faststart", tmp]
        try:
            pr = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", **vio.NOWIN)
            dur = info.get("duration") or 1
            for line in pr.stdout:
                if line.startswith("out_time_ms="):
                    try:
                        PROXY[d]["progress"] = min(0.99, int(line.split("=")[1]) / 1e6 / dur)
                    except ValueError:
                        pass
            pr.wait()
            if pr.returncode:
                raise RuntimeError("ffmpeg")
            os.replace(tmp, out)
            PROXY[d] = {"state": "done", "progress": 1.0}
        except Exception as e:
            PROXY[d] = {"state": "error", "progress": None, "error": str(e)}
    threading.Thread(target=go, daemon=True).start()


def open_video(path):
    d = project.open_video(path)
    STATE["proj"] = d
    log("נפתח: " + path)
    if needs_proxy(d) and not os.path.exists(os.path.join(d, "proxy.mp4")):
        make_proxy(d)
    set_title()
    return d


def set_title():
    try:
        if WINDOW is not None and STATE["proj"]:
            WINDOW.set_title("Resub - " + os.path.basename(project.load(STATE["proj"])["video"]))
    except Exception:
        pass


FRAMES = {}


PEAKS = {}                        # project dir -> "busy" / "none" while/after making peaks.bin


def make_peaks(d):
    """Loudness of each video frame: ffmpeg decodes the sound at 2000 Hz mono, the loudest sample per frame,
    on a square-root scale (quiet speech still shows). A film with no sound gets "none"."""
    try:
        p = project.load(d); info = p["info"]
        fps = info["fps_num"] / info["fps_den"]
        n = int(p.get("n_frames") or info["duration"] * fps) + 1
        sr = 2000
        cmd = [vio.FFMPEG, "-v", "error", "-i", p["video"], "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"]
        r = subprocess.run(cmd, capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        a = np.abs(np.frombuffer(r.stdout, dtype=np.int16).astype(np.int32))
        if not a.size:
            PEAKS[d] = "none"; return
        st = np.unique(np.minimum(np.ceil(np.arange(n) * sr / fps).astype(np.int64), a.size - 1))
        out = np.zeros(n, np.int32)
        m = np.maximum.reduceat(a, st)                 # loudest sample from each frame's start to the next's
        out[:len(m)] = m
        v = np.sqrt(out / 32768.0)
        v = np.clip(v / max(1e-6, np.percentile(v, 99.5)), 0, 1)
        tmp = os.path.join(d, "peaks.bin.tmp")
        with open(tmp, "wb") as f:
            f.write((v * 255).astype(np.uint8).tobytes())
        os.replace(tmp, os.path.join(d, "peaks.bin"))
        PEAKS.pop(d, None)
    except Exception as e:
        log(f"גל הקול לא נוצר: {e}")
        PEAKS[d] = "none"


def frame_jpg(f, w):
    d = STATE["proj"]; p = project.load(d); info = p["info"]
    key = (d, f)
    img = FRAMES.get(key)
    if img is None:
        img = vio.grab(p["video"], f, info)
        if img is None:
            return None
        if len(FRAMES) > 24:
            FRAMES.pop(next(iter(FRAMES)))
        FRAMES[key] = img
    if w and w < img.shape[1]:
        img = cv2.resize(img, (w, int(img.shape[0] * w / img.shape[1])), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()


# ------------------------------------------------------------------ dialogs (pywebview)
VIDEO_EXT = "*.mp4 *.mkv *.mov *.m4v *.avi *.webm *.ts *.m2ts *.mts *.wmv *.flv *.mpg *.mpeg"


def pick_files(multi=False):
    import webview
    r = WINDOW.create_file_dialog(webview.OPEN_DIALOG, allow_multiple=multi,
                                  file_types=(f"וידאו ({VIDEO_EXT.replace(' ', ';')})", "כל הקבצים (*.*)"))
    return list(r or [])


def pick_folder():
    import webview
    r = WINDOW.create_file_dialog(webview.FOLDER_DIALOG)
    return r[0] if r else None


def save_dialog(name, folder, kind="srt"):
    import webview
    r = WINDOW.create_file_dialog(webview.SAVE_DIALOG, directory=folder, save_filename=name,
                                  file_types=(("ASS (*.ass)",) if kind == "ass" else ("SRT (*.srt)",)))
    if not r:
        return None
    return r if isinstance(r, str) else r[0]


def videos_in(folder):
    exts = {e[1:] for e in VIDEO_EXT.split()}
    out = []
    for dp, _, fs in os.walk(folder):
        for f in sorted(fs):
            if os.path.splitext(f)[1].lower() in exts:
                out.append(os.path.join(dp, f))
    return out


def bring_front():
    try:
        if WINDOW is not None:
            WINDOW.restore(); WINDOW.show()
    except Exception:
        pass


# ------------------------------------------------------------------ server
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if not isinstance(body, (bytes, bytearray)):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) or b"{}"
        return json.loads(raw)

    def _video(self, path):
        size = os.path.getsize(path)
        rng = self.headers.get("Range")
        a, b = 0, size - 1
        if rng and rng.startswith("bytes="):
            s, _, e = rng[6:].partition("-")
            if s:
                a = int(s); b = int(e) if e else size - 1
            else:
                a = size - int(e)
        b = min(b, size - 1, a + 8 * 1024 * 1024 - 1)
        self.send_response(206 if rng else 200)
        ext = os.path.splitext(path)[1].lower()
        self.send_header("Content-Type", {".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/quicktime",
                                          ".webm": "video/webm"}.get(ext, "video/mp4"))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(b - a + 1))
        if rng:
            self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(a)
            left = b - a + 1
            while left > 0:
                chunk = f.read(min(1 << 20, left))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return
                left -= len(chunk)

    def _static(self, name, ctype):
        with open(os.path.join(UI, name), "rb") as f:
            return self._send(200, f.read(), ctype)

    def do_GET(self):
        u = urlparse(self.path); q = parse_qs(u.query)
        try:
            return self._get(u, q)
        except Exception as e:
            traceback.print_exc()
            return self._send(500, {"error": str(e)})

    def _get(self, u, q):
        if u.path in ("/", "/index.html"):
            return self._static("index.html", "text/html; charset=utf-8")
        if u.path in ("/icon.png", "/splash.png"):
            return self._static(u.path[1:], "image/png")
        if u.path == "/favicon.ico":
            return self._send(204, b"", "image/x-icon")
        if u.path == "/api/ping":
            return self._send(200, {"app": "resub", "window": WINDOW is not None and not CLOSED.is_set(),
                                    "pid": os.getpid()})
        if u.path == "/api/status":
            LAST_POLL[0] = time.time()
            from . import notify
            notify.report_focus(q.get("f", ["1"])[0] == "1")
            d = STATE["proj"]
            px = PROXY.get(d) if d else None
            out = {k: STATE[k] for k in ("running", "job", "error", "progress", "stage", "cancelled", "done_n")}
            out.update(log=STATE["log"][-80:], elapsed=round(time.time() - STATE["t0"], 1) if STATE["running"] else 0,
                       proxy=px, queue=QUEUE, proj=d, update=UPDATE.get("info", {}).get("newer", False),
                       live={k: LIVE.get(k) for k in ("phase", "frame", "total", "found", "fps", "v", "done", "n", "deep_finds", "deep_n")}
                       | {"ncues": len(LIVE.get("cues") or [])})
            return self._send(200, out)
        if u.path == "/api/recent":
            return self._send(200, {"recent": project.recent()})
        if u.path == "/api/settings":
            from . import surya, ocr
            return self._send(200, {"settings": settings(), "surya": surya.status(), "gpu": ocr.gpu_available(),
                                    "langs": {k: v["he"] for k, v in ocr.LANGS.items()}, "version": _version()})
        if u.path == "/api/project":
            d = STATE["proj"]
            if not d:
                return self._send(200, {"error": "no project"})
            p = project.load(d)
            n = vio.count_frames(p["video"]) if not p.get("n_frames") else p["n_frames"]
            if not p.get("n_frames") and n:
                p["n_frames"] = n; project.save(d, p)
            return self._send(200, {"dir": d, "project": p, "cues": project.cues(d), "n_frames": n or int(p["info"]["duration"] * p["info"]["fps"]),
                                    "playable": play_path(d) is not None, "resume": resume_info(d, p)})
        if u.path == "/api/live.jpg":
            img = LIVE.get("img")
            return self._send(200, img, "image/jpeg") if img else self._send(404, {"error": "no frame"})
        if u.path == "/api/live_cues":
            since = int(q.get("since", ["0"])[0])
            return self._send(200, {"cues": (LIVE.get("cues") or [])[since:]})
        if u.path == "/api/peaks":
            # the sound's loudness per video frame (0-255), for the waveform under the cues; made once per project
            d = STATE["proj"]
            if not d:
                return self._send(404, {"error": "no project"})
            pk = os.path.join(d, "peaks.bin")
            if os.path.isfile(pk):
                with open(pk, "rb") as f:
                    return self._send(200, f.read(), "application/octet-stream")
            if d not in PEAKS:
                PEAKS[d] = "busy"
                threading.Thread(target=make_peaks, args=(d,), daemon=True).start()
            return self._send(202, {"state": PEAKS[d]})
        if u.path == "/api/video":
            path = play_path(STATE["proj"]) if STATE["proj"] else None
            if not path or not os.path.exists(path):
                return self._send(404, {"error": "no video"})
            return self._video(path)
        if u.path == "/api/frame":
            jpg = frame_jpg(int(q.get("f", ["0"])[0]), int(q.get("w", ["0"])[0]))
            return self._send(200, jpg, "image/jpeg") if jpg else self._send(404, {"error": "frame"})
        if u.path == "/api/thumb":
            # a picture for the recent list: one frame a fifth into the film, made once and kept in the project
            d = os.path.realpath(unquote(q.get("d", [""])[0]))
            if not d.startswith(os.path.realpath(project.root())) or not os.path.isfile(os.path.join(d, "project.json")):
                return self._send(404, {"error": "not found"})
            th = os.path.join(d, "thumb.jpg")
            if not os.path.isfile(th):
                try:
                    p = project.load(d); info = p["info"]
                    n = p.get("n_frames") or int(info["duration"] * info["fps_num"] / info["fps_den"])
                    img = vio.grab(p["video"], max(0, n // 5), info) if os.path.exists(p["video"]) else None
                except Exception:
                    img = None
                if img is None:
                    return self._send(404, {"error": "no frame"})
                img = cv2.resize(img, (480, int(img.shape[0] * 480 / img.shape[1])), interpolation=cv2.INTER_AREA)
                cv2.imwrite(th, img, [cv2.IMWRITE_JPEG_QUALITY, 82])
            with open(th, "rb") as f:
                return self._send(200, f.read(), "image/jpeg")
        if u.path == "/api/crop":
            name = os.path.basename(unquote(q.get("img", [""])[0]))
            full = os.path.join(STATE["proj"] or "", "crops", name)
            if not STATE["proj"] or not os.path.isfile(full):
                return self._send(404, {"error": "not found"})
            with open(full, "rb") as f:
                body = f.read()
            # a picture is the same until a new run writes it again: let the browser keep it (lists re-draw
            # often; 1,000 pictures fetched again on every re-draw made the window heavy)
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "max-age=86400")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            return
        self._send(404, {"error": "?"})

    def do_POST(self):
        u = urlparse(self.path)
        try:
            b = self._body()
            return self._post(u, b)
        except Exception as e:
            traceback.print_exc()
            return self._send(500, {"error": str(e)})

    def _post(self, u, b):
        if u.path == "/api/open":
            path = b.get("path")
            if b.get("pick"):
                fs = pick_files()
                path = fs[0] if fs else None
            if b.get("dir"):
                p = project.load(b["dir"]); path = p.get("video")
            if not path:
                return self._send(200, {"ok": False})
            if not os.path.exists(path):
                return self._send(200, {"ok": False, "error": "הקובץ לא נמצא: " + path})
            if STATE["running"] and STATE["job"] != "queue":
                return self._send(200, {"ok": False, "error": "עבודה רצה - חכה שתסתיים או בטל אותה"})
            open_video(path)
            return self._send(200, {"ok": True})
        if u.path == "/api/close":
            STATE["proj"] = None
            return self._send(200, {"ok": True})
        if u.path == "/api/run":
            if not STATE["proj"] and b["job"] in ("run", "reocr"):
                return self._send(200, {"ok": False, "error": "פתח וידאו קודם"})
            ok = start(b["job"], **{k: v for k, v in b.items() if k != "job"})
            return self._send(200, {"ok": ok, "error": None if ok else "עבודה אחרת רצה"})
        if u.path == "/api/cancel":
            STATE["cancel"] = True
            return self._send(200, {"ok": True})
        if u.path == "/api/cues":
            d = STATE["proj"]
            with LOCK:
                data = project.cues(d)
                data["cues"] = b["cues"]
                if isinstance(b.get("removed"), list):
                    data["removed"] = b["removed"]
                if isinstance(b.get("missed"), list):
                    data["missed"] = b["missed"]
                data["edited"] = time.time()
                project.save_cues(d, data)
            return self._send(200, {"ok": True})
        if u.path == "/api/regions":
            d = STATE["proj"]; p = project.load(d)
            regs = b.get("regions")
            if regs is None:                       # back to automatic
                p["regions"] = None; p["regions_locked"] = False
            else:
                for r in regs:
                    r["auto"] = False
                p["regions"] = regs; p["regions_locked"] = True
            project.save(d, p)
            return self._send(200, {"ok": True})
        if u.path == "/api/range":
            d = STATE["proj"]; p = project.load(d)
            r = b.get("range")
            p["range"] = [int(r[0]), int(r[1])] if r else None
            project.save(d, p)
            return self._send(200, {"ok": True})
        if u.path == "/api/export":
            from . import srt
            d = STATE["proj"]; p = project.load(d); s = settings()
            cues = project.cues(d)["cues"]
            kind = "ass" if b.get("fmt") == "ass" else "srt"
            path = b.get("path")
            if not path:
                if b.get("ask") and WINDOW is not None:
                    path = save_dialog(os.path.splitext(os.path.basename(p["video"]))[0] + "." + kind, os.path.dirname(p["video"]), kind)
                    if not path:
                        return self._send(200, {"ok": False})
                else:
                    path = srt.out_path(p["video"], overwrite=True)
                    if kind == "ass":
                        path = path[:-4] + ".ass"
            if kind == "ass":
                srt.write_ass(path, project.retime(d, cues), p.get("style"), p["info"])
            else:
                srt.write(path, project.retime(d, cues), tags=s["tags"], colour=s["colour"], rtl_marks=s["rtl_marks"])
            log("נשמר: " + path)
            n = sum(1 for c in cues if not c.get("deleted") and (c.get("text") or "").strip())
            return self._send(200, {"ok": True, "path": path, "n": n})
        if u.path == "/api/log":                      # errors in the window, so a hang leaves a trace
            log("חלון: " + str(b.get("msg", ""))[:800])
            return self._send(200, {"ok": True})
        if u.path == "/api/quit":                   # another Resub found this one without a window
            self._send(200, {"ok": True}); threading.Thread(target=_quit, daemon=True).start(); return
        if u.path == "/api/focus":
            try:
                WINDOW.restore(); WINDOW.show()
                if time.time() - LAST_POLL[0] > 10:   # the page stopped asking for news: black or stuck - reload it
                    WINDOW.load_url(URL[0])
            except Exception:
                pass
            return self._send(200, {"ok": True})
        if u.path == "/api/pick_exe":
            import webview
            r = WINDOW.create_file_dialog(webview.OPEN_DIALOG, file_types=("תוכנה (*.exe)", "כל הקבצים (*.*)")) if WINDOW else None
            return self._send(200, {"path": (list(r)[0] if r else None)})
        if u.path == "/api/subkit":
            from . import srt
            d = STATE["proj"]; p = project.load(d); s = settings()
            exe = subkit_exe(s.get("subkit_path"))
            if not exe:
                return self._send(200, {"ok": False, "error": "SubKit לא נמצא. אפשר לבחור את SubtitleEdit.exe בהגדרות."})
            path = srt.out_path(p["video"], overwrite=True)
            srt.write(path, project.retime(d, project.cues(d)["cues"]), tags=s["tags"], colour=s["colour"], rtl_marks=s["rtl_marks"])
            subprocess.Popen([exe, path], cwd=os.path.dirname(exe), **({"creationflags": 0x00000008} if os.name == "nt" else {}))
            log("נשמר ונפתח ב-SubKit: " + path)
            return self._send(200, {"ok": True, "path": path})
        if u.path == "/api/words":
            from . import words
            out = {}
            for k, t in (b.get("texts") or {}).items():
                out[k] = sorted({w for w in words.TOKEN.findall(t or "") if words.known(w) is False})
            return self._send(200, out)
        if u.path == "/api/reveal":
            path = b.get("path") or (project.load(STATE["proj"])["video"] if STATE["proj"] else "")
            if os.name == "nt" and path:
                subprocess.Popen(["explorer", "/select,", os.path.normpath(path)])
            return self._send(200, {"ok": True})
        if u.path == "/api/settings":
            save_settings(b.get("settings", {}))
            return self._send(200, {"ok": True})
        if u.path == "/api/surya":
            from . import surya, ocr
            act = b.get("act")
            if act == "install":
                surya.install_async()
            elif act == "remove":
                for k in [k for k in ocr.ENGINES if k[0] == "surya"]:
                    try:
                        ocr.ENGINES.pop(k).close()
                    except Exception:
                        pass
                surya.remove()
            return self._send(200, {"ok": True, "surya": surya.status()})
        if u.path == "/api/queue":
            act = b.get("act")
            if act == "files":
                for f in pick_files(True):
                    if not any(q["path"] == f for q in QUEUE):
                        QUEUE.append({"path": f, "status": "waiting", "msg": ""})
            elif act == "folder":
                d = pick_folder()
                for f in (videos_in(d) if d else []):
                    if not any(q["path"] == f for q in QUEUE):
                        QUEUE.append({"path": f, "status": "waiting", "msg": ""})
            elif act == "add":
                for f in b.get("paths", []):
                    if os.path.isdir(f):
                        for g in videos_in(f):
                            if not any(q["path"] == g for q in QUEUE):
                                QUEUE.append({"path": g, "status": "waiting", "msg": ""})
                    elif not any(q["path"] == f for q in QUEUE):
                        QUEUE.append({"path": f, "status": "waiting", "msg": ""})
            elif act == "remove":
                QUEUE[:] = [q for q in QUEUE if q["path"] != b.get("path") or q["status"] == "running"]
            elif act == "clear":
                QUEUE[:] = [q for q in QUEUE if q["status"] in ("waiting", "running")]
            elif act == "move":                       # up (-1) / down (+1) in the list
                i = next((k for k, q in enumerate(QUEUE) if q["path"] == b.get("path")), None)
                j = None if i is None else i + (1 if b.get("by", 1) > 0 else -1)
                if j is not None and 0 <= j < len(QUEUE):
                    QUEUE[i], QUEUE[j] = QUEUE[j], QUEUE[i]
            elif act == "start":
                save_queue()
                ok = start("queue")
                return self._send(200, {"ok": ok, "queue": QUEUE, "error": None if ok else "עבודה אחרת רצה"})
            save_queue()
            return self._send(200, {"ok": True, "queue": QUEUE})
        if u.path == "/api/update/check":
            from . import update
            try:
                UPDATE["info"] = update.check("")
                return self._send(200, dict(UPDATE["info"], ok=True))
            except Exception as e:
                return self._send(200, {"ok": False, "error": str(e)})
        if u.path == "/api/update/apply":
            if not UPDATE.get("info"):
                return self._send(200, {"ok": False})
            return self._send(200, {"ok": start("update")})
        if u.path == "/api/notify_test":
            from . import notify
            notify.toast("Resub", "כך תיראה התראה כשעבודה ארוכה מסתיימת")
            return self._send(200, {"ok": True})
        self._send(404, {"error": "?"})


def _version():
    try:
        from ._version import BUILD
        return BUILD
    except Exception:
        return 0


def free_port(start=8790):
    for p in range(start, start + 50):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", p)); return p
            except OSError:
                continue
    return 0


CLOSED = threading.Event()
LAST_POLL = [time.time()]
URL = [""]


class Srv(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        # the player drops a video request when it seeks - normal, not worth thousands of log lines
        if isinstance(sys.exc_info()[1], (ConnectionAbortedError, ConnectionResetError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


def _quit():
    """Leave for good: stop helper processes (Surya), then exit - a job thread or a worker must never keep a
    Resub with no window alive (a second Resub then opened a black window that could not be closed)."""
    time.sleep(0.2)
    try:
        import psutil
        for ch in psutil.Process().children(recursive=True):
            try:
                ch.kill()
            except Exception:
                pass
    except Exception:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(os.getpid())], capture_output=True,
                           creationflags=0x08000000)
    os._exit(0)


def _others():
    """Other Resubs already running: [(port, has_window)]."""
    import urllib.request
    out = []
    for p in range(8790, 8800):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{p}/api/ping", timeout=0.4) as r:
                j = json.load(r)
            if j.get("app") == "resub" and j.get("pid") != os.getpid():
                out.append((p, j.get("window", True)))
        except Exception:
            continue
    return out


def _post(p, path, body=None, timeout=5):
    import urllib.request
    req = urllib.request.Request(f"http://127.0.0.1:{p}{path}", data=json.dumps(body or {}).encode(), method="POST")
    return urllib.request.urlopen(req, timeout=timeout).read()


def _handoff(path):
    """If Resub is already open, ask it to open `path` and return True."""
    import urllib.request
    for p in range(8790, 8800):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{p}/api/ping", timeout=0.4) as r:
                if json.load(r).get("app") != "resub":
                    continue
            req = urllib.request.Request(f"http://127.0.0.1:{p}/api/open", data=json.dumps({"path": path}).encode(), method="POST")
            urllib.request.urlopen(req, timeout=30).read()
            return True
        except Exception:
            continue
    return False


def close_splash():
    try:
        import pyi_splash
        pyi_splash.close()
    except Exception:
        pass


def _after_update():
    if "--wait-pid" in sys.argv:
        from . import update
        i = sys.argv.index("--wait-pid")
        try:
            update.wait_pid(int(sys.argv[i + 1]))
        except Exception:
            traceback.print_exc()
        del sys.argv[i:i + 2]
    if getattr(sys, "frozen", False):
        try:
            from . import update
            update.cleanup_old()
        except Exception:
            traceback.print_exc()


def _auto_update_check():
    try:
        from . import update
        if getattr(sys, "frozen", False):
            UPDATE["info"] = update.check("")
    except Exception:
        pass


def subkit_exe(chosen=None):
    """SubKit (his own Subtitle Edit build): the path chosen in settings, the registered "open" command, or
    the installer's folder."""
    if chosen and os.path.isfile(chosen):
        return chosen
    if os.name == "nt":
        try:
            import winreg, shlex
            for key in (r"Software\Classes\Elior.SubtitleEdit.Subtitle\shell\open\command",):
                with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as k:
                    cmd = winreg.QueryValue(k, None)
                exe = cmd.split('"')[1] if cmd.startswith('"') else cmd.split(" ")[0]
                if os.path.isfile(exe):
                    return exe
        except Exception:
            pass
    la = os.environ.get("LOCALAPPDATA", "")
    for rel in (r"Programs\SubtitleEditElior\SubtitleEdit.exe", r"Programs\SubKit\SubKit.exe", r"Programs\SubKit\SubtitleEdit.exe"):
        f = os.path.join(la, rel)
        if la and os.path.isfile(f):
            return f
    return None


VIDEO_SUFFIX = tuple(x[1:] for x in VIDEO_EXT.split())


def _on_drop(e):
    """A video dropped on the window opens like Ctrl+O (pywebview gives the full path only to a drop
    handler registered from Python)."""
    try:
        files = (e.get("dataTransfer") or {}).get("files") or []
        paths = [f.get("pywebviewFullPath") for f in files if f.get("pywebviewFullPath")]
        vids = [p for p in paths if p.lower().endswith(VIDEO_SUFFIX)]
        if not vids:
            if paths:
                log("זה לא קובץ וידאו: " + os.path.basename(paths[0]))
            return
        if STATE["running"] and STATE["job"] != "queue":
            log("עבודה רצה - אפשר לפתוח סרט אחר כשהיא תסתיים")
            return
        open_video(vids[0])
    except Exception:
        traceback.print_exc()


def _bind_drop(*a):
    try:
        from webview.dom import DOMEventHandler
        doc = WINDOW.dom.document
        doc.events.dragover += DOMEventHandler(lambda e: None, True, True)
        doc.events.drop += DOMEventHandler(_on_drop, True, True)
    except Exception:
        traceback.print_exc()


def main():
    global WINDOW
    try:
        from . import notify
        notify.set_app_id()
    except Exception:
        pass
    _after_update()
    if "--server" not in sys.argv:
        # a Resub left running without its window is closed; one with a window is brought forward instead
        # of opening a second one next to it
        for p, has_window in _others():
            try:
                if not has_window:
                    _post(p, "/api/quit"); time.sleep(1.0)
                elif not [a for a in sys.argv[1:] if not a.startswith("-")]:
                    _post(p, "/api/focus"); close_splash(); return
            except Exception:
                pass
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    if args and os.path.exists(args[0]):
        if os.path.isfile(args[0]) and _handoff(os.path.abspath(args[0])):
            close_splash(); return
        try:
            if os.path.isdir(args[0]):
                QUEUE.extend({"path": f, "status": "waiting", "msg": ""} for f in videos_in(args[0]))
            else:
                open_video(os.path.abspath(args[0]))
        except Exception:
            traceback.print_exc()
    threading.Thread(target=_auto_update_check, daemon=True).start()

    def warm():                                   # the OCR models load in the background, before the first run
        try:
            from . import ocr
            s = settings()
            if ocr.can_read("paddle", s["lang"]):
                ocr.engine("paddle", s["lang"], s["quality"], s["gpu"])
        except Exception:
            traceback.print_exc()
    if "--server" not in sys.argv:
        threading.Thread(target=warm, daemon=True).start()
    port = free_port()
    srv = Srv(("127.0.0.1", port), H)
    srv.daemon_threads = True
    url = f"http://127.0.0.1:{port}/"
    URL[0] = url
    print("Resub:", url, flush=True)
    if "--server" in sys.argv:
        close_splash()
        srv.serve_forever(); return
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    if "--browser" not in sys.argv:
        try:
            import webview
            kw = dict(width=1600, height=980, min_size=(1100, 700), background_color="#161616")
            try:
                WINDOW = webview.create_window("Resub", url, maximized=settings().get("open_maximized", True), **kw)
            except TypeError:
                WINDOW = webview.create_window("Resub", url, **kw)
            try:
                WINDOW.events.closed += lambda *a: CLOSED.set()
            except Exception:
                pass
            try:
                WINDOW.events.loaded += _bind_drop      # every page load: the page may reload itself
            except Exception:
                pass
            close_splash()
            webview.start()
            CLOSED.set()
            _quit()                                  # the window is gone: nothing may keep Resub running
            return
        except Exception:
            traceback.print_exc()
            WINDOW = None
    close_splash()
    webbrowser.open(url)
    while True:
        time.sleep(3600)
