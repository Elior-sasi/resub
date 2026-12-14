"""Video I/O through ffmpeg pipes - frame exact, no seeking guesswork."""
import json, subprocess, os
from fractions import Fraction
import numpy as np

FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
FFPROBE = os.environ.get("FFPROBE", "ffprobe")
# no console windows flashing for ffmpeg/tesseract when running as a windowed Windows app
NOWIN = {"creationflags": 0x08000000} if os.name == "nt" else {}


def probe(path):
    out = subprocess.run([FFPROBE, "-v", "error", "-print_format", "json", "-show_streams",
                          "-show_format", path], capture_output=True, text=True, encoding="utf-8", errors="replace", check=True, **NOWIN).stdout
    if not out:
        raise RuntimeError("ffprobe לא הצליח לקרוא את הקובץ: " + os.path.basename(path))
    d = json.loads(out)
    v = next((s for s in d["streams"] if s["codec_type"] == "video"), None)
    if v is None:
        raise RuntimeError("אין וידאו בקובץ: " + os.path.basename(path))
    a = [s for s in d["streams"] if s["codec_type"] == "audio"]
    fps = Fraction(v.get("avg_frame_rate") or v["r_frame_rate"])
    if fps == 0:
        fps = Fraction(v["r_frame_rate"])
    dur = float(d["format"].get("duration", 0))
    return {"width": int(v["width"]), "height": int(v["height"]),
            "fps_num": fps.numerator, "fps_den": fps.denominator, "fps": float(fps),
            "duration": dur, "has_audio": bool(a), "pix_fmt": v.get("pix_fmt"),
            "codec": v.get("codec_name")}


def frames(path, w, h, scale=None, first=None, last=None):
    """Yield every decoded frame (BGR uint8) in order. scale=(sw,sh) to downscale.
    first/last (inclusive): only that stretch is converted and sent (counted by decoded frames: exact)."""
    flt = []
    if first is not None or last is not None:
        flt.append("trim=" + ":".join(x for x in (f"start_frame={first}" if first else "",
                                                     f"end_frame={last + 1}" if last is not None else "") if x))
    if scale:
        flt.append(f"scale={scale[0]}:{scale[1]}:flags=area")
    vf = ["-vf", ",".join(flt)] if flt else []
    ow, oh = scale if scale else (w, h)
    cmd = [FFMPEG, "-v", "error", "-i", path, "-map", "0:v:0", "-fps_mode", "passthrough",
           *vf, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=ow * oh * 3 * 4, **NOWIN)
    n = ow * oh * 3
    try:
        while True:
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            yield np.frombuffer(buf, np.uint8).reshape(oh, ow, 3)
    finally:
        p.stdout.close()
        p.wait()


class Writer:
    """Encode BGR frames, copy audio from src."""

    def __init__(self, out, src, info, crf=14, preset="veryfast", scale=None):
        fps = f"{info['fps_num']}/{info['fps_den']}"
        vf = ["-vf", f"scale={scale}:-2:flags=area"] if scale else []
        cmd = [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{info['width']}x{info['height']}", "-r", fps, "-i", "-",
               "-i", src, "-map", "0:v", "-map", "1:a?", "-c:a", "copy",
               *vf, "-c:v", "libx264", "-crf", str(crf), "-preset", preset,
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", out]
        self.out = out
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL, **NOWIN)

    def write(self, f):
        self.p.stdin.write(np.ascontiguousarray(f).tobytes())

    def abort(self):
        try:
            self.p.kill(); self.p.wait()
        except Exception:
            pass
        try:
            os.remove(self.out)
        except OSError:
            pass

    def close(self):
        self.p.stdin.close()
        self.p.wait()
        if self.p.returncode:
            raise RuntimeError("ffmpeg encode failed")


def load_json(p, default=None):
    if not os.path.exists(p):
        return default
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def save_json(p, d):
    with open(p, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)


def tc(frame, fps):
    s = frame / fps
    return f"{int(s // 60)}:{s % 60:05.2f}"


def grab(path, f, info):
    """Decode exactly frame f (accurate seek: decode from previous keyframe, keep first pts >= t)."""
    w, h, fps = info["width"], info["height"], info["fps"]
    t = max(0.0, (f - 0.3) / fps)
    cmd = [FFMPEG, "-v", "error", "-ss", f"{t:.6f}", "-i", path, "-map", "0:v:0", "-frames:v", "1",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    r = subprocess.run(cmd, capture_output=True, **NOWIN)
    if len(r.stdout) < w * h * 3:
        return None
    return np.frombuffer(r.stdout[:w * h * 3], np.uint8).reshape(h, w, 3).copy()


def frame_times(path, fps):
    """Presentation time of every frame (seconds from the start), from the packets - no decoding.
    None when the frame rate is constant (then frame / fps is exact)."""
    out = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                          "-of", "csv=p=0", path], capture_output=True, text=True, encoding="utf-8", errors="replace", **NOWIN).stdout
    ts = []
    for ln in (out or "").splitlines():
        try:
            ts.append(float(ln.strip().strip(",")))
        except ValueError:
            pass
    if len(ts) < 2:
        return None
    ts.sort()
    t0 = ts[0]
    ts = [t - t0 for t in ts]
    step = 1.0 / fps
    if all(abs((ts[i + 1] - ts[i]) - step) < 0.5 * step for i in range(len(ts) - 1)):
        return None
    return ts


def count_frames(path):
    """Number of video frames without decoding (packet count)."""
    out = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                          "stream=nb_read_packets", "-of", "csv=p=0", path], capture_output=True, text=True, encoding="utf-8", errors="replace", **NOWIN).stdout
    try:
        return int((out or "").strip().split(",")[0])
    except ValueError:
        return 0


def _start_time(path):
    out = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=start_time",
                          "-of", "csv=p=0", path], capture_output=True, text=True, encoding="utf-8", errors="replace",
                         **NOWIN).stdout
    try:
        return float((out or "0").strip().split(",")[0])
    except ValueError:
        return 0.0


def _merge(ranges):
    rs = []
    for a, b in sorted(ranges):
        if rs and a <= rs[-1][1] + 1:
            rs[-1][1] = max(rs[-1][1], b)
        else:
            rs.append([a, b])
    return rs


def frames_at(path, w, h, ranges, fps=None, times=None, chunk=150):
    """Only the frames in `ranges` [(a, b) inclusive], as (index, frame).
    Few ranges: one pass, picked by frame number. Many (a whole film's cues): in chunks of `chunk` ranges,
    each starting with a seek just before its first frame and picking by time - one expression with
    thousands of terms is too long for the Windows command line and slow to evaluate on every frame."""
    rs = _merge(ranges)
    if not rs:
        return
    by_time = len(rs) > chunk
    groups = [rs[i:i + chunk] for i in range(0, len(rs), chunk)] if by_time else [rs]
    if by_time:
        if fps is None:
            fps = probe(path)["fps"]
        t0 = _start_time(path)
        step = 1.0 / fps

        def tt(i):
            return (times[i] if times and i < len(times) else i * step) + t0
    n = w * h * 3
    for grp in groups:
        idx = [i for a, b in grp for i in range(a, b + 1)]
        if by_time:
            e = 0.45 * step
            expr = "+".join(f"between(t\\,{tt(a) - e:.4f}\\,{tt(b) + e:.4f})" for a, b in grp)
            ss = max(0.0, tt(grp[0][0]) - t0 - 3.0)
            cmd = [FFMPEG, "-v", "error", "-ss", f"{ss:.3f}", "-copyts", "-i", path, "-map", "0:v:0",
                   "-vf", f"select={expr}", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        else:
            expr = "+".join(f"between(n\\,{a}\\,{b})" for a, b in grp)
            cmd = [FFMPEG, "-v", "error", "-i", path, "-map", "0:v:0", "-vf", f"select={expr}", "-fps_mode",
                   "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=n * 4, **NOWIN)
        try:
            for i in idx:
                buf = p.stdout.read(n)
                if len(buf) < n:
                    break
                yield i, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        finally:
            p.stdout.close()
            p.kill()
            p.wait()
