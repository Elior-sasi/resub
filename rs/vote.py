"""Engine voting: every engine reads every picture of a cue (the frame as is, a cleaned black-on-white
version and a sharpened 2x version, from up to five frames of the cue). The reading the others agree with most wins. The agreement is
also the cue's confidence - low confidence sends the cue to review."""
import re, unicodedata
from difflib import SequenceMatcher
from . import words

VARIANT_W = {"o": 1.0, "c": 0.9, "u": 1.0}
ENGINE_W = {"paddle": 1.0, "surya": 1.0, "tesseract": 0.5}   # Tesseract is weaker: a tie-breaker
QUOTES = str.maketrans({"’": "'", "‘": "'", "`": "'", "´": "'", "“": '"', "”": '"', "״": '"', "׳": "'",
                        "…": "...", "–": "-", "—": "-", "‐": "-", "‑": "-", "„": '"', "«": '"', "»": '"',
                        "‟": '"', "‚": "'", "′": "'", "″": '"'})


def clean(text, lang="auto"):
    """Tidy one reading: quotes, spaces, the usual OCR slips in Latin text."""
    t = unicodedata.normalize("NFC", text or "").translate(QUOTES)
    t = re.sub(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069]", "", t)   # direction marks
    t = re.sub(r"(?<!\w)''|''(?!\w)|(?<=[\u05d0-\u05ea])''(?=[\u05d0-\u05ea])|(?<!\w),,(?=\w)", '"', t)   # " read as two marks
    t = re.sub(r"[\u0591-\u05bd\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7]", "", t)     # no niqqud / cantillation
    out = []
    for ln in t.split("\n"):
        ln = re.sub(r"\s+", " ", ln).strip()
        ln = re.sub(r"^[|/\\]+\s*|\s*[|/\\]+$", "", ln)                 # edges of the picture read as | or /
        if len(re.findall(r"\w", ln)) <= 1 and not re.fullmatch(r"[\w][?!.]*", ln or "x"):
            continue                                                          # a stray mark, not a line
        if len(re.findall(r"\w", ln)) == 1 and len(t.split("\n")) > 1:
            continue
        if re.search(r"[A-Za-z]", ln) and not re.search(r"[֐-׿぀-鿿]", ln):
            ln = re.sub(r"(?<![A-Za-z])\|(?![A-Za-z])", "I", ln)          # | read for I
            ln = re.sub(r"(?<=[a-z])\|", "l", ln)
            ln = re.sub(r"\s+([,.!?;:])", r"\1", ln)
            ln = re.sub(r"^[-–]\s*(?=\S)", "- ", ln)                       # dialogue dash
            ln = english(ln)
            ln = re.sub(r"(?<=[?.!,])-(?=[A-Z])", " -", ln)                # "you?-No" -> "you? -No" (next speaker)
        ln = re.sub(r"^[\.,'\"_~]{1,2}\s+(?=\w)", "", ln)                 # stray dots before the text
        ln = re.sub(r"^(?:[=*#~_^<>{}\[\]|/\\]+[\s.,]*)+(?=[\w\"'-])", "", ln)   # marks of the picture before the text
        ln = re.sub(r"\s[=*#~^<>{}\[\]|\\]{1,2}\s", " ", ln)
        if re.search(r"[\u0590-\u05ff]", ln):                            # Hebrew read in visual order: ?שלום -> שלום?
            m = re.match(r"^([?!.,:;…]+)\s*(.+?)$", ln)
            if m and not re.search(r"[?!.,:;]$", m.group(2)):
                ln = m.group(2) + m.group(1)
        out.append(ln)
    return "\n".join(out)


_CONTR = [
    (r"\b(I) m\b", r"\1'm"),
    (r"\b(you|we|they|You|We|They|who|Who|what|What) re\b", r"\1're"),
    (r"\b(I|you|we|they|he|she|it|You|We|They|He|She|It|that|That|there|There|who|Who) ll\b", r"\1'll"),
    (r"\b(I|you|we|they|You|We|They|who|Who|would|could|should|might|must) ve\b", r"\1've"),
    (r"\b(I|you|we|they|he|she|You|We|They|He|She) d\b", r"\1'd"),
    (r"\b(it|It|that|That|what|What|he|He|she|She|there|There|here|Here|who|Who|where|Where|let|Let|how|How|"
     r"everything|Everything|nothing|Nothing|something|Something|everyone|Everyone|one|One) s\b", r"\1's"),
    (r"\b(do|does|did|is|are|was|were|has|have|had|could|would|should|must|need|ca|wo|ai|might|Do|Does|Did|Is|"
     r"Are|Was|Were|Has|Have|Had|Could|Would|Should|Must|Need|Ca|Wo|Ai)n t\b", r"\1n't"),
    (r"\b(don|Don|can|Can|won|Won|isn|Isn|aren|Aren|doesn|Doesn|didn|Didn|wasn|Wasn|weren|Weren|couldn|Couldn|"
     r"wouldn|Wouldn|shouldn|Shouldn|haven|Haven|hasn|Hasn|hadn|Hadn|ain|Ain|mustn|needn) t\b", r"\1't"),
    (r"(?<![\w'])Il(?= [a-z])", "I'll"),                     # "Il ask you" - "I'll" read without the mark
    (r"(?<![\w'])Ill(?= (?:be|do|go|get|ask|tell|take|make|give|see|show|call|talk|come|kill|have|explain|never|"
     r"just|think|try|find|let|put|stay|wait|keep|pay|buy|bring|help|say|need|marry|send|teach|leave|work|"
     r"always|still|only|also|look|ever|eat|write|read|kick|break|cut|sleep)\b)", "I'll"),
    (r"(?<![\w'])Id(?= (?:like|love|rather|better|never|have|be|do|go|say|think|know|kill|give)\b)", "I'd"),
    (r"(?<![\w'])Ive(?= (?:been|got|had|seen|never|always|told|heard|done|made|known)\b)", "I've"),
    (r"(?<![\w'])Im(?= [a-z])", "I'm"),
    (r"(?<![\w'.])l(?=[ ',.?!])", "I"),                       # "-l heard", "l met her" - a lone l is I
]


def english(ln):
    """English as subtitles write it, where the reading lost a mark or read I as l: "You re" -> "You're",
    "don t" -> "don't", "Il ask" -> "I'll ask", "-l heard" -> "-I heard"."""
    for a, b in _CONTR:
        ln = re.sub(a, b, ln)
    return ln


def key(t):
    return re.sub(r"[\s\W_]+", "", t.lower())


def sim(a, b):
    ka, kb = key(a), key(b)
    if not ka and not kb:
        return 1.0
    if not ka or not kb:
        return 0.0
    return SequenceMatcher(None, ka, kb, autojunk=False).ratio()


def _w(c):
    return VARIANT_W.get(c["variant"], 1.0) * ENGINE_W.get(c["engine"], 1.0) * max(0.05, c["conf"])


def _dict_factor(text):
    r = words.ratio(text)
    return 1.0 if r is None else 0.7 + 0.6 * r            # all real words: x1.3; none: x0.7


def rover(base, cands, weights):
    """Character-level vote: every reading is lined up against `base`; at each place the letter (or the
    missing/extra letters) most readings agree on wins. Each engine slipping on a different letter still
    comes out right."""
    n = len(base)
    pos = [dict() for _ in range(n)]
    gaps = [dict() for _ in range(n + 1)]
    total = 0.0
    for c, w in zip(cands, weights):
        total += w
        C = c["text"]
        for tag, i1, i2, j1, j2 in SequenceMatcher(None, base, C, autojunk=False).get_opcodes():
            if tag == "equal":
                for k in range(i2 - i1):
                    pos[i1 + k][base[i1 + k]] = pos[i1 + k].get(base[i1 + k], 0) + w
            elif tag == "replace" and i2 - i1 == j2 - j1:
                for k in range(i2 - i1):
                    pos[i1 + k][C[j1 + k]] = pos[i1 + k].get(C[j1 + k], 0) + w
            elif tag == "replace":
                pos[i1][C[j1:j2]] = pos[i1].get(C[j1:j2], 0) + w
                for k in range(i1 + 1, i2):
                    pos[k][""] = pos[k].get("", 0) + w
            elif tag == "delete":
                for k in range(i1, i2):
                    pos[k][""] = pos[k].get("", 0) + w
            elif tag == "insert":
                gaps[i1][C[j1:j2]] = gaps[i1].get(C[j1:j2], 0) + w
    out = []
    for i in range(n + 1):
        g = gaps[i]
        ins = sum(g.values())
        if g:
            best = max(g, key=g.get)
            need = 0.5 if all(PUNCT.match(ch) for ch in best) else 1.0     # dots that some pictures lose
            if g[best] >= need * (total - ins) * 0.999:
                out.append(best)
        if i < n and pos[i]:
            win = max(pos[i], key=pos[i].get)
            if win == "" and PUNCT.match(base[i]) and pos[i].get(base[i], 0) * 2 >= pos[i][""]:
                win = base[i]                     # small dots and commas get lost in some pictures: keep them
            out.append(win)
    return re.sub(r" {2,}", " ", "".join(out)).strip()


PUNCT = re.compile(r"[.,!?;:\-\"'…]")


def fix_words(text, cands, weights):
    """A word that is not a real word, where other readings have a real word close to it, takes that word."""
    toks = list(words.TOKEN.finditer(text))
    if not toks:
        return text
    pool = {}
    for c, w in zip(cands, weights):
        for t in set(words.TOKEN.findall(c["text"])):
            pool[t] = pool.get(t, 0) + w
    out, last = [], 0
    for m in toks:
        t = m.group(0)
        best = None
        if words.known(t) is False:
            alts = [(sim(t, u), pw, u) for u, pw in pool.items() if u != t and words.known(u) and sim(t, u) >= 0.7]
            if alts:
                best = max(alts)[2]
        out.append(text[last:m.start()]); out.append(best or t); last = m.end()
    out.append(text[last:])
    return "".join(out)


DOUBLE = re.compile(r",(?=[.?!])|(?<=[?!])[.,](?!\.)")     # "caf,?" "today?." - a comma never stands before them


def punct(text, cands, weights):
    """Small marks - . , ? ' - and dialogue dashes - are lost in the cleaned black-on-white picture (its
    letter filter drops tiny pieces), so they are decided by the pictures as they are (and sharpened): the
    reading with the same letters that most of those agree on gives the marks."""
    pool = [(c, w) for c, w in zip(cands, weights) if c.get("variant") != "c"]
    if pool:
        E = lambda t: t.replace("...", "…")           # "..." is one mark, not three dots to vote on one by one
        r = rover(E(text), [dict(c, text=E(c["text"])) for c, _ in pool], [w for _, w in pool]).replace("…", "...")
        if _bare(r) == _bare(text):                    # only the marks may change here - no letter, no space
            text = r
    text = quotes(text)
    # an accent read as a comma: "caf,?" -> "café?" (when that is a word)
    text = re.sub(r"\b([^\W\d_]{2,}),(?=[.?!]|$)", lambda m: m.group(1) + "é" if m.group(1).lower() not in ("i",)
                  and words.known(m.group(1) + "é") else m.group(0), text, flags=re.M)
    text = re.sub(r"(?<!\.)\.{4,}|(?<![.\w])\.\.(?!\.)|(?<=\w)\.\.(?!\.)", "...", text)   # ".." / "...." -> "..."
    text = re.sub(r"\.\s\.\s\.", "...", text)                                   # ". . ." -> "..."
    text = re.sub(r"([:;])[.,:;]+", r"\1", text)                                  # "::" ":." -> ":"
    text = re.sub(r"(?<!\.)[.,]([:;])", r"\1", text)                              # ".:" ",;" -> ":" ";"
    return "\n".join(DOUBLE.sub("", ln) for ln in text.split("\n"))


def quotes(text):
    """Quote pairs: a quotation opened with " is closed with " - not with ' (a closing " often reads as ');
    and the other way round. A quote left open across cues (a letter read over several cues) stays open."""
    out = []
    for ln in text.split("\n"):
        if ln.startswith('"') and ln.count('"') == 1 and re.search(r"[\w.,!?]'$", ln):
            ln = ln[:-1] + '"'
        elif ln.endswith('"') and ln.count('"') == 1 and re.match(r"^'(?=\w)", ln):
            ln = '"' + ln[1:]
        ln = re.sub(r'"\s+([^"\n]*?)\s+"', lambda m: '"' + m.group(1) + '"', ln) if ln.count('"') == 2 else ln
        out.append(ln)
    return "\n".join(out)


def _bare(t):
    return re.sub(r" +", " ", re.sub(r"[^\w\s]", "", t)).strip()


def _more_lines(cs):
    """A line missed is the usual mistake, a line made up is not: when 2+ readings from the pictures as they are
    (o/u, other frames or engines) have more lines, and those lines start like the others' text, the vote is
    among the readings with that many lines ("Sorry for what?" vs "Sorry for what?\n- Saying \"shit\".")."""
    n = lambda c: len([l for l in c["text"].split("\n") if key(l)])
    most = max(n(c) for c in cs)
    if most < 2:
        return cs
    full = [c for c in cs if n(c) == most]
    sure = [c for c in full if c.get("variant", "o") != "c"]
    short = [c for c in cs if n(c) < most]
    if len(sure) < 2 or not short:
        return cs
    first = [key(l) for l in full[0]["text"].split("\n") if key(l)][0]
    if not all(sim(key(c["text"].split("\n")[0]), first) >= 0.7 for c in short if key(c["text"].split("\n")[0])):
        return cs                                            # the short ones are not the same first line
    # the extra line must be words, in 2+ of the readings - not bits of a sign ("2'P0127", "nipdn", "00")
    k_short = max(n(c) for c in short)
    extra = ["\n".join([l for l in c["text"].split("\n") if key(l)][k_short:]) for c in sure]
    good = [e for e in extra if (words.ratio(e) or 0) >= 0.5]
    if len(good) < 2:
        return cs
    return full


def decide(cands):
    """cands: [{engine, variant, k (frame), text, conf}] -> (text, conf 0..1, best cand, distinct readings).
    1. the reading closest to all the others (real words count extra), 2. letter by letter vote around it."""
    cs = [c for c in cands if key(c["text"])]
    if not cs:
        return "", 0.0, None, []
    cs = _more_lines(cs)
    w = [_w(c) * _dict_factor(c["text"]) for c in cs]
    S = [[1.0 if i == j else sim(a["text"], b["text"]) for j, b in enumerate(cs)] for i, a in enumerate(cs)]
    score = [sum(S[i][j] * w[j] for j in range(len(cs))) for i in range(len(cs))]
    i = max(range(len(cs)), key=lambda i: (score[i], w[i]))
    best = cs[i]
    text = best["text"]
    near = [j for j in range(len(cs)) if S[i][j] >= 0.6]
    if len(near) >= 3:
        r = rover(text, [cs[j] for j in near], [w[j] for j in near])
        if r and r != text and sim(r, text) >= 0.8:
            rb, rt = words.ratio(r), words.ratio(text)
            if rb is None or rt is None or rb >= rt:
                text = r
    text = fix_words(text, cs, w)
    text = punct(text, cs, w)
    tot = sum(w) + sum(0.6 for c in cands if not key(c["text"]))     # engines that read nothing count against
    agree = sum(sim(text, cs[j]["text"]) * w[j] for j in range(len(cs))) / tot if tot else 0.0
    conf = round(min(1.0, agree) * (0.5 + 0.5 * best["conf"]), 3)
    seen, distinct = set(), []
    if text != best["text"]:
        seen.add(text)
        distinct.append({"engine": "vote", "variant": "", "text": text, "conf": conf, "votes": round(min(1.0, agree), 3)})
    for j in sorted(range(len(cs)), key=lambda j: -score[j]):
        k = cs[j]["text"]
        if k in seen:
            continue
        seen.add(k)
        distinct.append({"engine": cs[j]["engine"], "variant": cs[j]["variant"], "text": k,
                         "conf": round(cs[j]["conf"], 3), "votes": round(score[j] / tot, 3) if tot else 0})
    return text, conf, best, distinct[:8]
