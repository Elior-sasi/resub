"""Runs inside Surya's own Python (not the app's). One JSON request per line on stdin:
{"paths": [...]} -> {"results": [[{"text", "conf", "box", "italic"}, ...], ...]} on stdout.
Prints {"ready": true} once the models are loaded."""
import json, os, re, sys

os.environ.setdefault("RECOGNITION_BATCH_SIZE", "48")
os.environ.setdefault("DETECTOR_BATCH_SIZE", "8")
sys.stdout.reconfigure(encoding="utf-8")
sys.stdin.reconfigure(encoding="utf-8")


def out(d):
    sys.stdout.write(json.dumps(d, ensure_ascii=False) + "\n"); sys.stdout.flush()


try:
    from PIL import Image
    from surya.foundation import FoundationPredictor
    from surya.recognition import RecognitionPredictor
    from surya.detection import DetectionPredictor
    found = FoundationPredictor()
    rec = RecognitionPredictor(found)
    det = DetectionPredictor()
except Exception as e:
    out({"error": f"{type(e).__name__}: {e}"})
    sys.exit(1)

import torch
out({"ready": True, "device": str(found.model.device) if hasattr(found, "model") else ("cuda" if torch.cuda.is_available() else "cpu")})
TAG = re.compile(r"</?[a-zA-Z][^>]*>")

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        req = json.loads(line)
        ims = [Image.open(p).convert("RGB") for p in req["paths"]]
        preds = rec(ims, det_predictor=det, math_mode=False, sort_lines=True)
        res = []
        for pr in preds:
            ls = []
            for tl in pr.text_lines:
                raw = tl.text or ""
                it = "<i>" in raw
                t = TAG.sub("", raw).replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").strip()
                if t:
                    ls.append({"text": t, "conf": float(tl.confidence or 0), "box": [float(v) for v in tl.bbox], "italic": it})
            res.append(ls)
        out({"results": res})
    except Exception as e:
        out({"error": f"{type(e).__name__}: {e}"})
