"""OCR engines. Each engine reads a picture of one cue (one to three lines) and returns its lines:
[{"text", "conf" 0..1, "box": [x0, y0, x1, y1]}], top to bottom.

- paddle: PaddleOCR models (PP-OCRv6 / v5) through RapidOCR + ONNX Runtime, inside the app. On Windows the
  build ships onnxruntime-directml, so it runs on the graphics card with nothing to install.
- surya: Surya OCR 0.17 (PyTorch) in its own Python, set up once from the preferences (rs/surya.py).
  The only engine here that reads Hebrew."""
import os, re, threading
import numpy as np, cv2

# UI language -> what each engine can do with it. paddle: (ocr_version, lang_type) or None
LANGS = {
    "auto": {"he": "אוטומטי: אנגלית, יפנית, סינית ושפות לטיניות", "paddle": ("PP-OCRv6", "ch")},
    "en": {"he": "אנגלית", "paddle": ("PP-OCRv6", "en")},
    "ja": {"he": "יפנית", "paddle": ("PP-OCRv6", "japan")},
    "zh": {"he": "סינית", "paddle": ("PP-OCRv6", "ch")},
    "latin": {"he": "שפות לטיניות (צרפתית, ספרדית, גרמנית...)", "paddle": ("PP-OCRv6", "latin")},
    "ko": {"he": "קוריאנית", "paddle": ("PP-OCRv5", "korean")},
    "ru": {"he": "רוסית ושפות קיריליות", "paddle": ("PP-OCRv5", "eslav")},
    "ar": {"he": "ערבית", "paddle": ("PP-OCRv5", "arabic")},
    "th": {"he": "תאית", "paddle": ("PP-OCRv5", "th")},
    "el": {"he": "יוונית", "paddle": ("PP-OCRv5", "el")},
    "hi": {"he": "הינדי", "paddle": ("PP-OCRv5", "devanagari")},
    "he": {"he": "עברית (רק Surya)", "paddle": None},
}
RTL = re.compile(r"[֐-ࣿיִ-﷿ﹰ-ﻼ]")


def models_dir():
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~/.cache")
    d = os.path.join(base, "Resub", "models")
    os.makedirs(d, exist_ok=True)
    return d


def gpu_available():
    if os.environ.get("RS_NO_GPU"):
        return False
    try:
        import onnxruntime as ort
        return "DmlExecutionProvider" in ort.get_available_providers()
    except Exception:
        return False


class Paddle:
    name = "paddle"
    label = "PaddleOCR"

    def __init__(self, lang="auto", quality="auto", gpu=True):
        spec = LANGS.get(lang, LANGS["auto"])["paddle"]
        if spec is None:
            raise ValueError("PaddleOCR does not read this language")
        from rapidocr import RapidOCR
        from rapidocr.utils.typings import OCRVersion, LangRec, LangDet, ModelType
        ver, lt = spec
        v = OCRVersion.PPOCRV6 if ver == "PP-OCRv6" else OCRVersion.PPOCRV5
        use_gpu = bool(gpu and gpu_available())
        if quality == "auto":                     # the big model is ~20x slower: only on the graphics card
            quality = "medium" if use_gpu else "small"
        mt = {"small": ModelType.SMALL, "medium": ModelType.MEDIUM}.get(quality, ModelType.SMALL) \
            if ver == "PP-OCRv6" else ModelType.MOBILE
        self.quality = quality if ver == "PP-OCRv6" else "mobile"

        def params_for(mt):
            p = {"Global.log_level": "error", "Global.use_cls": False, "Global.text_score": 0.3,
                 "Det.limit_type": "max", "Det.limit_side_len": 1280, "Det.box_thresh": 0.4,
                 "Det.ocr_version": v, "Rec.ocr_version": v, "Det.model_type": mt, "Rec.model_type": mt,
                 "Rec.lang_type": LangRec(lt), "Det.lang_type": LangDet.CH}
            if ver == "PP-OCRv6":                 # one model reads all of them; small and medium ship with the app
                p["Rec.lang_type"] = LangRec.CH
            else:
                p["Global.model_root_dir"] = models_dir()
            if use_gpu:
                p["EngineConfig.onnxruntime.use_dml"] = True
            return p
        try:
            self.eng = RapidOCR(params=params_for(mt))
        except Exception:
            if mt != ModelType.MEDIUM:
                raise
            self.eng = RapidOCR(params=params_for(ModelType.SMALL)); self.quality = "small"
        self.gpu = use_gpu
        self.lock = threading.Lock()

    def read(self, img):
        with self.lock:
            r = self.eng(img)
        out = []
        if r is None or r.boxes is None:
            return out
        for pts, t, s in zip(r.boxes, r.txts, r.scores):
            pts = np.asarray(pts)
            t = (t or "").strip()
            if not t:
                continue
            out.append({"text": t, "conf": float(s), "box": [float(pts[:, 0].min()), float(pts[:, 1].min()),
                                                              float(pts[:, 0].max()), float(pts[:, 1].max())]})
        return lines(out)


def lines(boxes):
    """Pieces found on the same row become one line (left to right, or right to left for Hebrew/Arabic);
    rows top to bottom."""
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: (b["box"][1] + b["box"][3]) / 2)
    rows = []
    for b in boxes:
        cy = (b["box"][1] + b["box"][3]) / 2; h = b["box"][3] - b["box"][1]
        if rows:
            r = rows[-1]
            rcy = np.mean([(x["box"][1] + x["box"][3]) / 2 for x in r]); rh = np.mean([x["box"][3] - x["box"][1] for x in r])
            if abs(cy - rcy) < 0.5 * max(h, rh):
                r.append(b); continue
        rows.append([b])
    out = []
    for r in rows:
        rtl = sum(len(RTL.findall(x["text"])) for x in r) > sum(len(x["text"]) for x in r) / 3
        r.sort(key=lambda x: -x["box"][0] if rtl else x["box"][0])
        sep = "" if all(_cjk(x["text"]) for x in r) else " "
        n = sum(len(x["text"]) for x in r) or 1
        out.append({"text": sep.join(x["text"] for x in r),
                    "conf": sum(x["conf"] * len(x["text"]) for x in r) / n,
                    "box": [min(x["box"][0] for x in r), min(x["box"][1] for x in r),
                            max(x["box"][2] for x in r), max(x["box"][3] for x in r)],
                    "italic": any(x.get("italic") for x in r),
                    "parts": [{"box": x["box"], "text": x["text"]} for x in r]})
    return out


def _cjk(t):
    return bool(re.search(r"[぀-ヿ㐀-鿿가-힯]", t))


class Tesseract:
    """Tesseract 5 (Apache 2.0) with the "best" Hebrew + English models - a third, independent voice for Hebrew,
    next to Surya. In the Windows app: tesserocr (Tesseract inside the wheel) and tessdata shipped with the app.
    Elsewhere: the tesseract program, if installed."""
    name = "tesseract"
    label = "Tesseract"
    gpu = False
    LANG = {"he": "heb+eng"}

    def __init__(self, lang="he"):
        import shutil, subprocess
        self.lang = self.LANG.get(lang, "heb+eng")
        self.lock = threading.Lock()
        self.api = None
        td = tessdata()
        try:
            import tesserocr
            self.api = tesserocr.PyTessBaseAPI(path=td or tesserocr.get_languages()[0], lang=self.lang,
                                               psm=tesserocr.PSM.SINGLE_BLOCK, oem=tesserocr.OEM.LSTM_ONLY)
            self.tess = tesserocr
        except ImportError:
            self.exe = shutil.which("tesseract")
            if not self.exe:
                raise RuntimeError("Tesseract לא נמצא")
            self.td = td
            self.sp = subprocess

    def read(self, img):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        if g.shape[0] < 60:                       # Tesseract wants letters at least ~20 px tall
            g = cv2.resize(g, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        if float(g.mean()) < 128:                 # dark picture: it reads dark text on light best
            g = 255 - g
        pad = max(10, g.shape[0] // 4)            # and wants some room around the text
        g = cv2.copyMakeBorder(g, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=int(np.median(g)))
        with self.lock:
            return lines(self._api(g) if self.api else self._exe(g))

    def _api(self, g):
        # (boxes come back in the padded picture's pixels; only their order and size matter here)
        from PIL import Image
        T = self.tess
        self.api.SetImage(Image.fromarray(g))
        out = []
        for _, box, _, _ in self.api.GetComponentImages(T.RIL.TEXTLINE, True) or []:
            self.api.SetRectangle(box["x"], box["y"], box["w"], box["h"])
            t = (self.api.GetUTF8Text() or "").strip()
            if t:
                out.append({"text": t, "conf": max(0.0, self.api.MeanTextConf() / 100.0),
                            "box": [box["x"], box["y"], box["x"] + box["w"], box["y"] + box["h"]]})
        return out

    def _exe(self, g):
        ok, png = cv2.imencode(".png", g)
        cmd = [self.exe, "stdin", "stdout", "-l", self.lang, "--psm", "6", "--oem", "1", "tsv"]
        if self.td:
            cmd[1:1] = ["--tessdata-dir", self.td]
        r = self.sp.run(cmd, input=png.tobytes(), capture_output=True)
        rows = {}
        for ln in r.stdout.decode("utf-8", "replace").splitlines()[1:]:
            c = ln.split("\t")
            if len(c) < 12 or not c[11].strip() or float(c[10]) < 0:
                continue
            key = (c[2], c[3], c[4])
            x, y, w, h = (int(v) for v in c[6:10])
            rows.setdefault(key, []).append((c[11], float(c[10]) / 100, [x, y, x + w, y + h]))
        out = []
        for ws in rows.values():
            out.append({"text": " ".join(w[0] for w in ws), "conf": sum(w[1] for w in ws) / len(ws),
                        "box": [min(w[2][0] for w in ws), min(w[2][1] for w in ws), max(w[2][2] for w in ws), max(w[2][3] for w in ws)]})
        return out


def tessdata():
    """Folder with heb/eng .traineddata: shipped with the app, or RS_TESSDATA, or the system's."""
    import sys
    for d in (os.environ.get("RS_TESSDATA"), os.path.join(getattr(sys, "_MEIPASS", ""), "tessdata") if getattr(sys, "frozen", False) else None,
              os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "tessdata")):
        if d and os.path.exists(os.path.join(d, "heb.traineddata")):
            return d
    return None


ENGINES = {}
_ELOCK = threading.Lock()


def engine(name, lang="auto", quality="auto", gpu=True):
    """One loaded engine per (name, language) for the whole app."""
    key = (name, lang, quality, gpu)
    with _ELOCK:
        if key not in ENGINES:
            if name == "paddle":
                ENGINES[key] = Paddle(lang, quality, gpu)
            elif name == "tesseract":
                ENGINES[key] = Tesseract(lang)
            elif name == "surya":
                from . import surya
                ENGINES[key] = surya.Client()
            else:
                raise ValueError(name)
        return ENGINES[key]


def can_read(name, lang):
    if name == "paddle":
        return LANGS.get(lang, LANGS["auto"])["paddle"] is not None
    if name == "surya":
        from . import surya
        return surya.ready()
    if name == "tesseract":
        if lang not in Tesseract.LANG:
            return False
        try:
            import tesserocr  # noqa: F401
            return tessdata() is not None
        except ImportError:
            import shutil
            return shutil.which("tesseract") is not None
    return False
