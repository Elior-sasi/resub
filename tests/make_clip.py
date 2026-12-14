"""Test clip with burned-in subtitles over a moving background, plus the truth (truth.json).
Bottom subs: white with a black outline, a two-line cue, an italic cue, a yellow speaker, a cue that
follows another after 2 frames, Japanese, a fade-in. A sign line at the top ({\\an8}) over other cues.
usage: python tests/make_clip.py out.mp4 [--he]   (--he: Hebrew cues, for the Surya test)"""
import json, os, subprocess, sys
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

OUT = sys.argv[1]
HEB = "--he" in sys.argv
W, H, FPS, N = 1280, 720, 24, 420


def font(*names):
    dirs = [r"C:\Windows\Fonts", "/usr/share/fonts/truetype/liberation", "/usr/share/fonts/truetype/dejavu",
            "/usr/share/fonts/opentype/noto", "/System/Library/Fonts"]
    for n in names:
        for d in dirs:
            p = os.path.join(d, n)
            if os.path.exists(p):
                return p
    raise SystemExit("no font: " + ", ".join(names))


F_REG = font("arialbd.ttf", "LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf")
F_IT = font("arialbi.ttf", "LiberationSans-BoldItalic.ttf", "DejaVuSans-BoldOblique.ttf")
F_JA = font("YuGothB.ttc", "msgothic.ttc", "NotoSansCJK-Bold.ttc", "NotoSansCJK-Regular.ttc")

CUES = [  # start, end (frames, inclusive), text, style
    (12, 60, "Where are you going?", {}),
    (66, 120, "I have to find her.\nShe's still out there.", {}),
    (126, 170, "Wait for me!", {"italic": True}),
    (176, 230, "We don't have much time.", {"color": "#ffe14d"}),
    (233, 280, "Then let's run.", {}),
    (290, 340, "どこへ行くの？", {"ja": True}),
    (352, 400, "Together, always.", {"fade": 5, "fadeout": 5}),
    (150, 260, "CENTRAL STATION", {"top": True}),
]

if HEB:
    CUES = [
        (12, 60, "לאן אתה הולך?", {}),
        (66, 120, "אני חייב למצוא אותה.\nהיא עדיין שם בחוץ.", {}),
        (126, 170, "חכה לי!", {}),
        (176, 230, "אין לנו הרבה זמן.", {"color": "#ffe14d"}),
        (233, 280, "אז בוא נרוץ.", {}),
        (352, 400, "ביחד, תמיד.", {"fade": 5, "fadeout": 5}),
        (150, 260, "תחנה מרכזית", {"top": True}),
    ]
    F_REG = font("arialbd.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf")


def visual(t):
    from PIL import features
    if not HEB or features.check("raqm"):      # with raqm Pillow lays Hebrew out right to left itself
        return t
    from bidi.algorithm import get_display
    return get_display(t)


r = np.random.default_rng(7)
big = np.zeros((1000, 2800, 3), np.float32)
for k in range(420):
    c = r.uniform(10, 245, 3).tolist()
    cv2.circle(big, (int(r.integers(0, 2800)), int(r.integers(0, 1000))), int(r.integers(12, 130)), c, -1)
for k in range(40):   # bright and dark edges near the subtitle zone, like a real picture
    x = int(r.integers(0, 2800)); cv2.rectangle(big, (x, 600), (x + int(r.integers(20, 200)), 1000), (235, 235, 235) if k % 2 else (20, 20, 20), -1)
big = cv2.GaussianBlur(big, (0, 0), 3).astype(np.uint8)


def draw(img, text, st, alpha):
    L = Image.fromarray(img[..., ::-1]).convert("RGBA")
    over = Image.new("RGBA", L.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    f = ImageFont.truetype(F_JA if st.get("ja") else F_IT if st.get("italic") else F_REG, 30 if st.get("top") else 40)
    fill = st.get("color", "#ffffff")
    rgb = tuple(int(fill[i:i + 2], 16) for i in (1, 3, 5))
    lines = text.split("\n")
    lh = 52
    y0 = 40 if st.get("top") else H - 40 - lh * len(lines)
    for i, ln in enumerate(lines):
        ln = visual(ln)
        b = d.textbbox((0, 0), ln, font=f, stroke_width=3)
        x = (W - (b[2] - b[0])) / 2 - b[0]
        d.text((x, y0 + i * lh), ln, font=f, fill=rgb + (int(255 * alpha),), stroke_width=3,
               stroke_fill=(0, 0, 0, int(255 * alpha)))
    return np.array(Image.alpha_composite(L, over).convert("RGB"))[..., ::-1]


ff = os.environ.get("FFMPEG", "ffmpeg")
p = subprocess.Popen([ff, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                      "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                      "-metadata", "title=פרק 1 - 第1話 «test»",  # non-ASCII metadata: ffprobe's JSON must still be read
                      OUT], stdin=subprocess.PIPE)
for i in range(N):
    img = big[100 + i // 3:100 + i // 3 + H, 80 + i * 3:80 + i * 3 + W].copy()
    for a, b, text, st in CUES:
        if a <= i <= b:
            fade = st.get("fade", 0)
            alpha = min(1.0, (i - a + 1) / fade) if fade else 1.0
            fo = st.get("fadeout", 0)
            if fo:
                alpha = min(alpha, (b - i + 1) / fo)
            img = draw(img, text, st, alpha)
    p.stdin.write(np.ascontiguousarray(img).tobytes())
p.stdin.close(); p.wait()
truth = [{"a": a, "b": b, "text": t, **st} for a, b, t, st in CUES]
with open(os.path.splitext(OUT)[0] + ".truth.json", "w", encoding="utf-8") as f:
    json.dump({"fps": FPS, "cues": truth}, f, ensure_ascii=False, indent=1)
print("ok", OUT)
