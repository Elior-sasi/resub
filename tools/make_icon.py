"""Builds the app icon (blue tile, a magnifier with R over a subtitle), the installer bitmap and the
splash. usage: python tools/make_icon.py [bold font]"""
import os, sys
from PIL import Image, ImageDraw, ImageFont

FONT = sys.argv[1] if len(sys.argv) > 1 else "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
BLUE, WHITE, YELLOW, LIGHT = (20, 115, 230), (255, 255, 255), (255, 209, 102), (190, 215, 255)


def draw(size=1024, small=False):
    """Option 2 (a magnifier over a subtitle) in option 3's colours."""
    k = size / 100
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, size - 1, size - 1], radius=22 * k, fill=BLUE)
    w = (8 if small else 6.5) * k
    d.rounded_rectangle([12.5 * k, 62.5 * k, 75 * k, 72.5 * k], radius=5 * k, fill=WHITE)
    d.rounded_rectangle([22.5 * k, 76.5 * k, 65 * k, 85 * k], radius=4.5 * k, fill=LIGHT)
    d.ellipse([42.5 * k, 17.5 * k, 82.5 * k, 57.5 * k], outline=YELLOW, width=int(w))
    d.line([77.5 * k, 52.5 * k, 90 * k, 65 * k], fill=YELLOW, width=int(8.5 * k))
    f = ImageFont.truetype(FONT, int((30 if small else 27.5) * k))
    d.text((62.5 * k, 45.5 * k), "R", font=f, fill=WHITE, anchor="ms")
    return im


os.makedirs("assets", exist_ok=True)
big = draw()
big.save("assets/icon.png")
big.resize((128, 128), Image.LANCZOS).save("rs/ui/icon.png")
sizes = [16, 20, 24, 32, 40, 48, 64, 128, 256]
frames = [draw(1024, small=s <= 32).resize((s, s), Image.LANCZOS) for s in sizes]
frames[-1].save("assets/icon.ico", sizes=[(s, s) for s in sizes], append_images=frames[:-1])
wz = Image.new("RGB", (55, 58), (255, 255, 255))
wz.paste(draw(1024, True).resize((48, 48), Image.LANCZOS), (3, 5), draw(1024, True).resize((48, 48), Image.LANCZOS))
wz.save("assets/icon_wizard.bmp")
sp = Image.new("RGB", (720, 300), (22, 22, 22))
sp.paste(big.resize((150, 150), Image.LANCZOS), (40, 75), big.resize((150, 150), Image.LANCZOS))
d = ImageDraw.Draw(sp)
d.text((220, 150), "Resub", font=ImageFont.truetype(FONT, 84), fill=WHITE, anchor="lm")
d.text((224, 215), "burned-in subtitles to SRT", font=ImageFont.truetype(FONT, 24), fill=(190, 215, 255), anchor="lm")
sp.save("assets/splash.png")
print("ok")
