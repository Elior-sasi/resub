"""What the subtitle looks like: italic (slant of the strokes) and fill colour."""
import numpy as np, cv2


def italic(mask):
    """Slant of the letters: the shear that makes the strokes most upright. >0.12 = italic.
    mask: bool letters (one or more lines)."""
    m = mask.astype(np.uint8) * 255
    if m.sum() < 255 * 60:
        return 0.0
    ys, xs = np.nonzero(m)
    m = m[ys.min():ys.max() + 1, max(0, xs.min() - 4):xs.max() + 5]
    h, w = m.shape
    best, bs = 0.0, -1.0
    pad = int(0.5 * h) + 2
    m = cv2.copyMakeBorder(m, 0, 0, pad, pad, cv2.BORDER_CONSTANT, 0)
    for s in np.linspace(-0.45, 0.45, 19):
        M = np.float32([[1, s, -s * h / 2], [0, 1, 0]])
        r = cv2.warpAffine(m, M, (m.shape[1], h), flags=cv2.INTER_NEAREST)
        p = r.sum(axis=0).astype(np.float64)
        sc = float((p * p).sum())
        if sc > bs:
            bs, best = sc, float(s)
    return best                         # shear that straightens it: positive for letters leaning right


def colour(bgr, mask):
    """Fill colour (hex) from the inside of the letters (edges blend with the outline)."""
    k = np.ones((3, 3), np.uint8)
    inner = cv2.erode(mask.astype(np.uint8), k).astype(bool)
    if inner.sum() < 30:
        inner = mask
    if inner.sum() < 10:
        return None
    px = bgr[inner].reshape(-1, 3).astype(np.float32)
    v = px.max(axis=1)
    px = px[v >= np.percentile(v, 75)]                   # the bright core, not the rim or the picture showing through
    b, g, r = np.median(px, axis=0)
    return "#%02x%02x%02x" % (int(r), int(g), int(b))


def is_white(hx):
    if not hx:
        return True
    r, g, b = int(hx[1:3], 16), int(hx[3:5], 16), int(hx[5:7], 16)
    return min(r, g, b) >= 190 and max(r, g, b) - min(r, g, b) <= 40


def near(a, b, tol=60):
    if not a or not b:
        return a == b
    x = [int(a[i:i + 2], 16) for i in (1, 3, 5)]; y = [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return sum((p - q) ** 2 for p, q in zip(x, y)) ** 0.5 <= tol
