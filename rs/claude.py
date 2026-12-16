"""Claude checks the cues the engines did not agree on: it gets the picture of the cue, what each engine
read, and the cues before and after it (context), and writes the text. Claude API (an API key from
console.anthropic.com); by default only cues marked for review are sent, so a film costs cents; with
'claude_all' every cue is (about $2 a feature film with Sonnet 5.5)."""
import base64, json, os, re, threading, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor

URL = "https://api.anthropic.com/v1/messages"
VERSIONS = ("2026-10-21", "2023-06-01")
MODEL = "claude-sonnet-5-5"
LANG_NAME = {"he": "Hebrew", "ja": "Japanese", "en": "English", "zh": "Chinese", "ko": "Korean", "ru": "Russian",
             "ar": "Arabic", "th": "Thai", "el": "Greek", "hi": "Hindi", "latin": "a Latin-script language"}


class KeyError_(RuntimeError):
    pass


def _post(key, body, timeout=60):
    data = json.dumps(body).encode()
    last = None
    for ver in VERSIONS:
        req = urllib.request.Request(URL, data=data, method="POST", headers={
            "x-api-key": key, "anthropic-version": ver, "content-type": "application/json"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    return json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                msg = e.read().decode("utf-8", "replace")[:300]
                if e.code in (401, 403):
                    raise KeyError_("מפתח ה-API של Claude לא תקין (" + str(e.code) + ")")
                if e.code in (429, 500, 502, 503, 529):
                    time.sleep(2 * (attempt + 1)); last = msg; continue
                if e.code in (400, 402) and "credit balance" in msg.lower():
                    raise KeyError_("אין יתרה בחשבון ה-API של Claude - צריך להוסיף קרדיט ב-console.anthropic.com > Billing")
                if e.code == 400 and "version" in msg.lower():
                    last = msg; break                      # try the older API version
                raise RuntimeError(f"Claude API {e.code}: {msg}")
            except urllib.error.URLError as e:
                last = str(e); time.sleep(2)
    raise RuntimeError("Claude API לא זמין: " + str(last)[:200])


def _prompt(c, before, after, lang):
    cands = "\n".join(f"- {k['engine']}: {k['text']!r}" for k in (c.get("cands") or [])[:6] if k.get("engine") != "claude")
    ctx = "\n".join(["Before:"] + [f"  {t!r}" for t in before] + ["After:"] + [f"  {t!r}" for t in after])
    ln = LANG_NAME.get(lang, "")
    return (
        "The image is a burned-in subtitle cut from a video frame. Transcribe its text exactly"
        + (f" (it is in {ln})" if ln else "") + ".\n"
        "Rules: keep the line breaks as in the image; keep the punctuation and dialogue dashes as shown; "
        "Hebrew/Arabic in logical order with punctuation at the end of the sentence; no niqqud; "
        "do not translate, fix grammar or add words that are not in the image. "
        "The subtitle font may lack accented letters and draw them wrong (\"café\" printed as \"caf,\"): "
        "write the word that was meant.\n"
        f"OCR engines read:\n{cands or '- (nothing)'}\n"
        f"Neighbouring subtitles, for context only:\n{ctx}\n"
        "Also say what the text is: \"subtitle\" if it is a burned-in subtitle (dialogue or a translation added over "
        "the picture), \"scene\" if it is part of the filmed scene or the film's own graphics - a sign, a logo, "
        "a T-shirt print, a screen, an opening or closing credit.\n"
        'Answer with JSON only: {"text": "<the text>", "sure": true or false, "kind": "subtitle" or "scene"}')


def ask(key, img_path, c, before, after, lang, model=MODEL):
    with open(img_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    body = {"model": model, "max_tokens": 400, "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}},
        {"type": "text", "text": _prompt(c, before, after, lang)}]}]}
    r = _post(key, body)
    txt = "".join(b.get("text", "") for b in r.get("content", []) if b.get("type") == "text")
    m = re.search(r"\{.*\}", txt, re.S)
    if not m:
        return None
    try:
        j = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return {"text": str(j.get("text") or "").strip(), "sure": bool(j.get("sure")),
            "scene": str(j.get("kind") or "").lower().startswith("scene")}


def check(d, cues, s, log=print, prog=None, only=None, save=None):
    """Send cues marked for review (or the ids in `only`) to Claude. Changes `cues` in place; returns how many
    it changed. save(): called as answers come (the caller keeps it to once a minute) - each answered cue gets
    '_cl', so a run resumed after a stop does not send it again."""
    from . import vote
    key = (s.get("claude_key") or "").strip()
    if not key:
        return 0
    live = [c for c in cues if not c.get("deleted")]
    idx = {id(c): n for n, c in enumerate(live)}
    todo = [c for c in live if not c.get("_cl") and (c["id"] in only if only is not None else c.get("review") and not c.get("checked"))
            and c.get("img") and os.path.exists(os.path.join(d, "crops", c["img"]))]
    if not todo:
        return 0
    log(f"Claude בודק {len(todo)} כתוביות")
    lang = s.get("lang", "auto")
    model = s.get("claude_model") or MODEL
    done = [0]; changed = [0]; err = []
    lock = threading.Lock()

    def one(c):
        if err:
            return
        n = idx[id(c)]
        before = [x["text"] for x in live[max(0, n - 2):n]]
        after = [x["text"] for x in live[n + 1:n + 3]]
        try:
            r = ask(key, os.path.join(d, "crops", c["img"]), c, before, after, lang, model)
        except KeyError_ as e:
            err.append(str(e)); return
        except Exception as e:
            log(f"Claude: {e}"); r = None
        with lock:
            done[0] += 1
            if prog:
                prog(done[0] / len(todo))
            if save:
                save()                           # the cues as answered so far (this one not yet)
            if r:
                c["_cl"] = True
            if not r or not vote.key(r["text"]):
                return
            if r.get("scene"):
                # Claude sees a sign / logo / shirt / credit, not a subtitle: marked for review, never removed alone
                c["review"] = True; c["claude_scene"] = True
            t = vote.punct(vote.clean(r["text"]), [], [])    # the same clean-up as the OCR readings ("caf,?" -> "café?")
            ocr = [k["text"] for k in (c.get("cands") or []) if k.get("engine") != "claude"]
            close = max([vote.sim(t, o) for o in ocr] or [0])
            c["cands"] = [{"engine": "claude", "variant": "", "text": t, "conf": 1.0 if r["sure"] else 0.7,
                           "votes": round(close, 3)}] + [k for k in (c.get("cands") or []) if k.get("engine") != "claude"]
            if close < 0.5:                      # far from everything the engines saw: do not trust it alone
                if not c.get("review") and t != c["text"]:
                    c["review"] = True; c["claude_diff"] = True     # Claude reads something else: have a look
                return
            was_review = bool(c.get("review"))
            if not was_review and t != c["text"]:
                # a cue the readings agreed on: Claude changes it only when sure and close to what was read;
                # otherwise it is marked for review, with Claude's reading as a choice
                if not (r["sure"] and close >= 0.8):
                    c["review"] = True; c["claude_diff"] = True
                    return
                c["claude_fix"] = True
            if t != c["text"]:
                changed[0] += 1
            c["text"] = t
            if r["sure"] and close >= 0.7 and not c.get("claude_scene"):
                # sure, close, and a subtitle by Claude's eye: also a cue marked only for its colour (a real
                # pinkish subtitle at 00:31:24 of Bonjour Monsieur Shlomi stayed in review though Claude was sure)
                if c.pop("odd_colour", None):
                    c["colour_ok"] = True
                c["review"] = False
                c["conf"] = max(c.get("conf", 0), 0.9)
            c["claude"] = True

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(one, todo))
    for c in live:                               # the step ended: nothing to resume from
        c.pop("_cl", None)
    if err:
        raise RuntimeError(err[0])
    diff = sum(1 for c in todo if c.get("claude_diff"))
    log(f"Claude עבר על {len(todo)} כתוביות: תיקן {changed[0]}" + (f", {diff} סומנו לבדיקה כי Claude קרא אחרת" if diff else ""))
    return changed[0]
