"""Builds the app icon (option B in option C's colours: a white speech bubble with scan corners, the R and a
two subtitle bars, on blue), the installer bitmap and the splash. usage: python tools/make_icon.py [bold font]"""
import os, sys
from PIL import Image, ImageDraw, ImageFont

FONT = sys.argv[1] if len(sys.argv) > 1 else "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
BLUE, WHITE, Y = (20, 115, 230), (255, 255, 255), (255, 209, 102)


def corners(d, x0, y0, x1, y1, col, w, L):
    for (x, y, dx, dy) in [(x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)]:
        d.line([x, y, x + L * dx, y], fill=col, width=w); d.line([x, y, x, y + L * dy], fill=col, width=w)


def draw(size=1024, small=False):
    k = size / 100
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, size - 1, size - 1], radius=22 * k, fill=BLUE)
    d.rounded_rectangle([12.5 * k, 15 * k, 87.5 * k, 70 * k], radius=11 * k, fill=WHITE)
    d.polygon([(25 * k, 67.5 * k), (42.5 * k, 67.5 * k), (22.5 * k, 86 * k)], fill=WHITE)
    if not small:
        corners(d, 21 * k, 22.5 * k, 79 * k, 62.5 * k, BLUE, int(3.5 * k), 9 * k)
    f = ImageFont.truetype(FONT, int((32 if small else 25) * k))
    d.text((50 * k, (44 if small else 41) * k), "R", font=f, fill=BLUE, anchor="ms")
    d.rounded_rectangle([35 * k, (47 if small else 45) * k, 65 * k, (53 if small else 50.5) * k], radius=3 * k, fill=Y)
    d.rounded_rectangle([41 * k, (56.5 if small else 53.5) * k, 59 * k, (61.5 if small else 58) * k], radius=2.5 * k, fill=(190, 215, 255))
    return im


os.makedirs("assets", exist_ok=True)
big = draw()
big.save("assets/icon.png")
big.resize((128, 128), Image.LANCZOS).save("rs/ui/icon.png")
sizes = [16, 20, 24, 32, 40, 48, 64, 128, 256]
frames = [draw(1024, small=s <= 32).resize((s, s), Image.LANCZOS) for s in sizes]
frames[-1].save("assets/icon.ico", sizes=[(s, s) for s in sizes], append_images=frames[:-1])
sm = draw(1024, True).resize((48, 48), Image.LANCZOS)
wz = Image.new("RGB", (55, 58), (255, 255, 255)); wz.paste(sm, (3, 5), sm); wz.save("assets/icon_wizard.bmp")
sp = Image.new("RGB", (720, 300), (22, 22, 22))
b150 = big.resize((150, 150), Image.LANCZOS); sp.paste(b150, (40, 75), b150)
d = ImageDraw.Draw(sp)
d.text((220, 150), "Resub", font=ImageFont.truetype(FONT, 84), fill=WHITE, anchor="lm")
d.text((224, 215), "burned-in subtitles to SRT", font=ImageFont.truetype(FONT, 24), fill=(170, 200, 240), anchor="lm")
sp.save("assets/splash.png")
pv = Image.new("RGB", (620, 300), (24, 24, 28)); x = 20
for s in [256, 64, 32, 16]:
    fr = next(f for f, z in zip(frames, sizes) if z == s); pv.paste(fr, (x, 150 - s // 2), fr); x += s + 40
pv.save("assets/icon_preview.png")
print("ok")
