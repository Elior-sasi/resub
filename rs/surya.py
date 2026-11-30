"""Surya OCR (github.com/datalab-to/surya 0.17, code Apache 2.0, weights free for personal use) - the
second engine, and the one that reads Hebrew. It runs in its own Python with PyTorch, set up once on demand
in %LOCALAPPDATA%/Resub/surya (~3 GB with an NVIDIA card, ~1 GB without): uv (a Python installer) is
downloaded from GitHub, then Python 3.11, PyTorch and surya-ocr; the models come from Hugging Face on the
first run. The app talks to it through rs/surya_worker.py over stdin/stdout."""
import os, sys, json, shutil, subprocess, threading, zipfile, urllib.request

VERSION = "0.17.1"
UV_ZIP = "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip"
STATE = {"state": "idle", "progress": None, "what": "", "error": ""}
_T = [None]
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def home():
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~/.cache")
    return os.path.join(base, "Resub", "surya")


def _py():
    h = home()
    return os.path.join(h, "venv", "Scripts", "python.exe") if os.name == "nt" else os.path.join(h, "venv", "bin", "python")


def ready():
    return os.path.exists(_py()) and os.path.exists(os.path.join(home(), "ok"))


def has_nvidia():
    if os.name != "nt":
        return shutil.which("nvidia-smi") is not None
    try:
        import ctypes
        ctypes.WinDLL("nvcuda.dll")
        return True
    except OSError:
        return False


def _get(url, dst, part=None):
    tmp = dst + ".part"
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Resub"}), timeout=120) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0); done = 0
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b); done += len(b)
            if part and total:
                STATE["progress"] = part[0] + (part[1] - part[0]) * done / total
    os.replace(tmp, dst)


def _run(cmd, part=None, what=""):
    STATE["what"] = what
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=NOWIN)
    if p.returncode != 0:
        raise RuntimeError((p.stderr or p.stdout or "").strip()[-400:])
    if part:
        STATE["progress"] = part[1]


def _env():
    e = dict(os.environ)
    e["MODEL_CACHE_DIR"] = os.path.join(home(), "models")
    e["HF_HOME"] = os.path.join(home(), "hf")
    e["PYTHONIOENCODING"] = "utf-8"
    e.pop("PYTHONPATH", None); e.pop("PYTHONHOME", None)
    return e


def worker_path():
    """The worker script, copied next to Surya's Python (the app's own files may be inside the exe)."""
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "surya_worker.py")
    dst = os.path.join(home(), "surya_worker.py")
    os.makedirs(home(), exist_ok=True)
    if not os.path.exists(dst) or open(src, "rb").read() != open(dst, "rb").read():
        shutil.copyfile(src, dst)
    return dst


def install():
    """Set Surya up (blocking). Safe to run again: finished parts are kept."""
    h = home(); os.makedirs(h, exist_ok=True)
    STATE.update(state="installing", progress=0.0, error="")
    try:
        uv = shutil.which("uv") or os.path.join(h, "uv.exe" if os.name == "nt" else "uv")
        if not os.path.exists(uv):
            STATE["what"] = "מוריד את uv"
            z = os.path.join(h, "uv.zip"); _get(UV_ZIP, z, (0.0, 0.04))
            with zipfile.ZipFile(z) as zf:
                zf.extractall(h)
            os.remove(z)
        if not os.path.exists(_py()):
            _run([uv, "venv", "--python", "3.11", os.path.join(h, "venv")], (0.04, 0.1), "מתקין Python")
        gpu = has_nvidia()
        idx = "https://download.pytorch.org/whl/cu126" if gpu else "https://download.pytorch.org/whl/cpu"
        _run([uv, "pip", "install", "--python", _py(), "torch==2.7.1", "--index-url", idx], (0.1, 0.6),
             "מוריד את PyTorch" + (" לכרטיס NVIDIA" if gpu else ""))
        _run([uv, "pip", "install", "--python", _py(), f"surya-ocr=={VERSION}", "transformers<4.57"], (0.6, 0.72), "מתקין את Surya")
        STATE["what"] = "מוריד את המודלים של Surya (פעם אחת)"
        c = Client(timeout=3600)
        c.close()
        open(os.path.join(h, "ok"), "w").close()
        STATE.update(state="ready", progress=1.0, what="")
    except Exception as e:
        STATE.update(state="error", error=str(e)[:300], what="")
        raise


def install_async():
    if _T[0] and _T[0].is_alive():
        return
    def go():
        try:
            install()
        except Exception:
            pass
    _T[0] = threading.Thread(target=go, daemon=True)
    _T[0].start()


def status():
    if ready() and STATE["state"] != "installing":
        STATE["state"] = "ready"
    return dict(STATE, ready=ready(), gpu=has_nvidia())


def remove():
    shutil.rmtree(home(), ignore_errors=True)
    STATE.update(state="idle", progress=None, what="", error="")


class Client:
    """A running Surya worker. Loading the models takes a while, so it stays up for the whole session."""
    name = "surya"
    label = "Surya"
    gpu = True

    def __init__(self, timeout=600):
        self.lock = threading.Lock()
        self.p = subprocess.Popen([_py(), worker_path()], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", env=_env(),
                                  creationflags=NOWIN, bufsize=1)
        first = self._line(timeout)
        if not first.get("ready"):
            raise RuntimeError("Surya לא נטען: " + str(first.get("error", "?")))
        self.device = first.get("device", "")

    def _line(self, timeout):
        box = {}

        def rd():
            box["l"] = self.p.stdout.readline()
        t = threading.Thread(target=rd, daemon=True); t.start(); t.join(timeout)
        if "l" not in box or not box["l"]:
            raise RuntimeError("Surya לא ענה")
        return json.loads(box["l"])

    def read_paths(self, paths, chunk=24, prog=None):
        out = []
        with self.lock:
            for i in range(0, len(paths), chunk):
                part = paths[i:i + chunk]
                self.p.stdin.write(json.dumps({"paths": part}, ensure_ascii=False) + "\n"); self.p.stdin.flush()
                r = self._line(900)
                if "error" in r:
                    raise RuntimeError("Surya: " + r["error"])
                from .ocr import lines
                out += [lines(ls) for ls in r["results"]]
                if prog:
                    prog(min(1.0, (i + len(part)) / max(1, len(paths))))
        return out

    def read(self, img):
        import tempfile, cv2
        fd, p = tempfile.mkstemp(suffix=".png"); os.close(fd)
        try:
            cv2.imwrite(p, img)
            return self.read_paths([p])[0]
        finally:
            os.remove(p)

    def close(self):
        try:
            self.p.stdin.close(); self.p.wait(10)
        except Exception:
            self.p.kill()
