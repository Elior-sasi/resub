"""Word lists (Hebrew and English, the 50,000 most common words in film and TV subtitles - FrequencyWords,
from OpenSubtitles) - used to prefer a reading made of real words when the engines disagree."""
import os, re, sys

_SETS = {}
TOKEN = re.compile(r"[A-Za-z][A-Za-z']+|[א-ת][א-ת\"']*")
PREFIX = "ובלמהשכ"


def _dir():
    for d in (os.environ.get("RS_WORDS"),
              os.path.join(getattr(sys, "_MEIPASS", ""), "words") if getattr(sys, "frozen", False) else None,
              os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "words")):
        if d and os.path.isdir(d):
            return d
    return None


def words(lang):
    if lang not in _SETS:
        s = set()
        d = _dir()
        p = os.path.join(d, f"{lang}.txt") if d else None
        if p and os.path.exists(p):
            with open(p, encoding="utf-8", errors="ignore") as f:
                for ln in f:
                    w = ln.split(" ")[0].strip()
                    if w:
                        s.add(w.lower())
        _SETS[lang] = s
    return _SETS[lang]


def known(tok):
    if re.match(r"[א-ת]", tok):
        W = words("he")
        if not W:
            return None
        t = tok.replace('"', "").replace("'", "")
        if t in W or tok in W:
            return True
        for k in (1, 2):                      # ו/ה/ב/ל/מ/ש/כ glued to the front
            if len(t) > k + 1 and all(c in PREFIX for c in t[:k]) and t[k:] in W:
                return True
        return False
    W = words("en")
    if not W:
        return None
    t = tok.lower().strip("'")
    return t in W or t.rstrip("s") in W or t.replace("'", "") in W


def ratio(text):
    """Share of the words in `text` that are real words, or None when nothing can be checked (no list,
    Japanese, numbers only)."""
    toks = TOKEN.findall(text or "")
    res = [known(t) for t in toks]
    res = [r for r in res if r is not None]
    if not res:
        return None
    return sum(res) / len(res)
