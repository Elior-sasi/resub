"""Builds the app icon (teal tile, white R, two subtitle bars with a scan line), the installer bitmap and the
splash. usage: python tools/make_icon.py [bold font]"""
import os, sys
from PIL import Image, ImageDraw, ImageFont

FONT = sys.argv[1] if len(sys.argv) > 1 else "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
TEAL, DARK, WHITE, SCAN = (16, 150, 140), (10, 60, 58), (255, 255, 255), (255, 209, 102)


def draw(size=1024, small=False):
    k = size / 100
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, size - 1, size - 1], radius=22 * k, fill=TEAL)
    f = ImageFont.truetype(FONT, int((62 if small else 56) * k))
    d.text((50 * k, 58 * k), "R", font=f, fill=WHITE, anchor="ms")
    d.rounded_rectangle([16 * k, 66 * k, 84 * k, 75 * k], radius=4 * k, fill=WHITE)
    if not small:
        d.rounded_rectangle([28 * k, 79 * k, 72 * k, 87 * k], radius=4 * k, fill=(205, 240, 236))
    d.rectangle([12 * k, (69.5 if small else 76) * k, 88 * k, (72.5 if small else 78) * k], fill=SCAN)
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
d.text((224, 215), "burned-in subtitles to SRT", font=ImageFont.truetype(FONT, 24), fill=(160, 200, 196), anchor="lm")
sp.save("assets/splash.png")
print("ok")
