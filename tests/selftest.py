import os
"""Engine test on a generated clip (tests/make_clip.py): every cue found, frame-exact times, the right text,
italic, colour and top position. usage: python tests/selftest.py [--he]  (--he needs Surya installed)"""
import json, os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from rs import project, pipeline, srt, vote  # noqa: E402
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

he = "--he" in sys.argv
tmp = tempfile.mkdtemp(prefix="resub_test_")
os.environ["RS_HOME"] = tmp
clip = os.path.join(tmp, "clip.mp4")
subprocess.run([sys.executable, os.path.join(HERE, "make_clip.py"), clip] + (["--he"] if he else []), check=True)
truth = json.load(open(os.path.splitext(clip)[0] + ".truth.json", encoding="utf-8"))
d = project.open_video(clip)
s = {"surya": he, "paddle": not he, "lang": "he" if he else "auto", "tesseract": he}
data = pipeline.run(d, s, stage=lambda n, a, b: print("##", n, flush=True))
cues = data["cues"]
print("deep check:", [(m["why"], m["a"], m["text"]) for m in data.get("missed", [])])
if not he and [m for m in data.get("missed", []) if m["why"] != "speech"]:
    bad_pre = [f"deep check flags text the run already has: {[m['text'] for m in data['missed'] if m['why'] != 'speech']}"]
else:
    bad_pre = []
for c in cues:
    print(c["id"], c["pos"], c["a"], c["b"], repr(c["text"]), c["conf"], "italic" if c["italic"] else "", c["color"])
bad = list(bad_pre)
for t in truth["cues"]:
    m = [c for c in cues if c["pos"] == ("top" if t.get("top") else "bottom") and c["a"] <= (t["a"] + t["b"]) / 2 <= c["b"]]
    if not m:
        bad.append(f"missing: {t['text']!r}"); continue
    c = m[0]
    if abs(c["a"] - t["a"]) > 1 or abs(c["b"] - t["b"]) > 1:      # fades too: within one frame
        bad.append(f"timing {t['text']!r}: {c['a']}-{c['b']} vs {t['a']}-{t['b']}")
    if vote.sim(c["text"], t["text"]) < 0.9:
        bad.append(f"text {c['text']!r} vs {t['text']!r}")
    if t.get("italic") and not c["italic"]:
        bad.append(f"not italic: {t['text']!r}")
    if not t.get("italic") and c["italic"]:
        bad.append(f"italic by mistake: {t['text']!r}")
    if t.get("color"):
        from rs import style
        if not style.near(c["color"], t["color"], 70):
            bad.append(f"colour {c['color']} vs {t['color']}")
if len(cues) != len(truth["cues"]):
    bad.append(f"{len(cues)} cues, expected {len(truth['cues'])}")
out = srt.write(os.path.join(tmp, "out.srt"), cues)
txt = open(out, encoding="utf-8-sig").read()
print(txt)
for need in (["{\\an8}"] + ([] if he else ["<i>", "<font color="])):
    if need not in txt:
        bad.append("srt lacks " + need)
pj = project.load(d)
ass = srt.render_ass(cues, pj.get("style"), pj["info"])
print(ass[:900])
print("style:", pj.get("style"))
if not pj.get("style"):
    bad.append("no style found by the print-check")
elif not he and abs(pj["style"]["size"] - 40) > 4:
    bad.append(f"font size {pj['style']['size']} (40 drawn)")
for need in ("Style: Default,", "{\\an8}", "Dialogue:"):
    if need not in ass:
        bad.append("ass lacks " + need)
# text in the picture that is not a subtitle (dark print on a light screen) is painted over before reading
import cv2
import numpy as np
from rs import pipeline, ocr as _ocr, scan as _scan
img = np.zeros((150, 900, 3), np.uint8); img[:] = (40, 60, 50)
cv2.rectangle(img, (600, 10), (890, 140), (235, 225, 225), -1)
cv2.putText(img, "Question 12", (615, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (90, 30, 20), 3, cv2.LINE_AA)
cv2.putText(img, "Where to?", (150, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 9, cv2.LINE_AA)
cv2.putText(img, "Where to?", (150, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
_pe = _ocr.engine("paddle", "auto", "small", False)
_out, _nd, _only = pipeline.strip_graphics(img, _scan.Ink(32, 240, 0.5, wide=False, hues=[]), _pe.read(img))
_txt = " ".join(l["text"] for l in _pe.read(_out))
print("graphics:", _nd, _only, repr(_txt))
if _only or "Where" not in _txt or "12" in _txt:
    bad.append(f"sign not painted over: {_txt!r}")
# a credit at the side ("Casting ...", white with a shadow like a subtitle) is skipped; a subtitle in the middle is not
def _card(x, txt):
    im = np.zeros((120, 1280, 3), np.uint8); im[:] = (40, 60, 50)
    cv2.putText(im, txt, (x, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 9, cv2.LINE_AA)
    cv2.putText(im, txt, (x, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3, cv2.LINE_AA)
    return im
_ink = _scan.Ink(32, 240, 0.5, wide=False, hues=[])
_side = _card(60, "Casting Esther Kling"); _mid = _card(470, "Casting Esther Kling")
if not pipeline.strip_graphics(_side, _ink, _pe.read(_side), cx=640, W=1280)[2] or \
        pipeline.strip_graphics(_mid, _ink, _pe.read(_mid), cx=640, W=1280)[2]:
    bad.append("credit at the side / subtitle in the middle told apart wrong")
# a grey logo over a white subtitle ("DOLBY SR" / "That silence"): the logo goes, the subtitle stays
_lg = np.zeros((170, 1280, 3), np.uint8); _lg[:] = (20, 20, 20)
for _y, _t, _col, _ow, _fw in ((60, "DOLBY STEREO", (175, 175, 175), 4, 2), (140, "That silence", (255, 255, 255), 9, 3)):
    cv2.putText(_lg, _t, (470, _y), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), _ow, cv2.LINE_AA)
    cv2.putText(_lg, _t, (470, _y), cv2.FONT_HERSHEY_SIMPLEX, 1.3, _col, _fw, cv2.LINE_AA)
_o, _n, _al = pipeline.strip_graphics(_lg, _ink, _pe.read(_lg), cx=640, W=1280)
_tx = " ".join(l["text"] for l in _pe.read(_o))
if _al or "silence" not in _tx or "DOLBY" in _tx:
    bad.append(f"grey logo over a subtitle: {_tx!r}")
# a subtitle on a pale wall with a thin grey outline has little "ink" - it is still a subtitle, not a sign
_pw = np.zeros((170, 1280, 3), np.uint8); _pw[:] = (190, 175, 185)
for _y, _t in ((70, "I'm still mad at you."), (140, "-I know, I'm sorry.")):
    cv2.putText(_pw, _t, (420, _y), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (110, 100, 110), 6, cv2.LINE_AA)
    cv2.putText(_pw, _t, (420, _y), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3, cv2.LINE_AA)
_o, _n, _al = pipeline.strip_graphics(_pw, _ink, _pe.read(_pw), cx=640, W=1280)
if _al or _n:
    bad.append(f"subtitle on a pale wall taken for a sign ({_n} pieces)")
if not pipeline._junk({"text": "re\n120 2"}) or pipeline._junk({"text": "17."}) or pipeline._junk({"text": "לא"}):
    bad.append("junk rule")
# a credit whose every line is centred far to one side
_cr = _card(90, "Director of Photography Itzik Portal")
if not pipeline.strip_graphics(_cr, _ink, _pe.read(_cr), cx=640, W=1280)[2]:
    bad.append("credit from the left edge not skipped")
if not pipeline._plate({"text": "27-896-35", "color": None}) or pipeline._plate({"text": "1,061,384.", "color": "#ffffff"}):
    bad.append("number plate rule")
# small marks are decided by the pictures as they are, not the cleaned one (which loses dots, dashes, apostrophes)
from rs import vote as _v
_cs = [{"engine": "paddle", "variant": v, "k": k, "conf": 1, "text": t} for k in range(5) for v, t in
       (("o", "You're out?\n- Why do you say that?"), ("u", "You're out?\n- Why do you say that?"),
        ("c", "You re out?\nWhy do you say that"), ("c", "You re out?,\nWhy do you say that"))]
_d = _v.decide(_cs)[0]
if _d != "You're out?\n- Why do you say that?":
    bad.append(f"marks vote: {_d!r}")
for _a, _b in (("What caf,?", "What café?"), ("He looks at pictures..", "He looks at pictures..."), ("I.D.?", "I.D.?")):
    if _v.punct(_a, [], []) != _b:
        bad.append(f"marks clean-up: {_a!r} -> {_v.punct(_a, [], [])!r}")
# quotes: closed with the same mark they open with
for _a, _b in (("\"I think, therefore I am'", "\"I think, therefore I am\""), ("'Stars Outside\"", "\"Stars Outside\""),
               ("\"And David sent Joab,", "\"And David sent Joab,"), ("«You pierce like", "\"You pierce like")):
    if _v.punct(_v.clean(_a), [], []) != _b:
        bad.append(f"quotes: {_a!r} -> {_v.punct(_v.clean(_a), [], [])!r}")
# marks one after another: kept where right ("...?", ".\"", "?!", "I.D.?"), fixed where not
for _a, _b in (("Are you...?", "Are you...?"), ("Wait,?", "Wait?"), ("Yes?.", "Yes?"), ("Note::", "Note:"),
               ("Me?-More modest too.", "Me? -More modest too."), ("some I.D.?", "some I.D.?"), ("Why?!", "Why?!"),
               ("\"Arrogance pays off.\"", "\"Arrogance pays off.\""), ("Wait. . . what?", "Wait... what?")):
    if _v.punct(_v.clean(_a), [], []) != _b:
        bad.append(f"marks in a row: {_a!r} -> {_v.punct(_v.clean(_a), [], [])!r}")
# a line missed in some frames: the readings with both lines win when 2+ pictures saw it
_cs = [dict(engine="paddle", variant=_vv, k=_k, conf=1, text=_t) for _k, _vv, _t in
       [(0, "o", "Sorry for what?"), (1, "o", "Sorry for what?"), (2, "o", "Sorry for what?"),
        (3, "o", "Sorry for what?\n- Saying"), (0, "u", "Sorry for what?\n- Saying \"shit\"."),
        (4, "o", "Sorry for what?\n- Saying \"shit\"."), (0, "c", "Sorry for what?\nSaying shit.")]]
if _v.decide(_cs)[0] != "Sorry for what?\n- Saying \"shit\".":
    bad.append(f"missed line: {_v.decide(_cs)[0]!r}")
# a short cue whose words sit inside the next one is its own cue ("On the Internet." at 01:20:41) - only whole lines merge
from rs import pipeline as _pp
if _pp._part_of("On the Internet.", "He filmed us doing \"stuff\"\nand put it on the Internet.") or \
        not _pp._part_of("So what? -So watch out,", "So what? -So watch out,\nboth of you. Why?"):
    bad.append("merge of a cue inside another")
# deep check keeps only subtitle-like text (signs, credits, Hebrew read as Latin go)
from rs.missed import keep_text as _kt
for _a in ("STIK", "rent", "PO JOT", "Ta87 ay 700", "old shirt...\ndifferent\nday", "The Fund For The Promotion Of Israeli Film",
           "Nn INn", "Didshirt..."):
    if _kt(_a):
        bad.append(f"deep check kept junk: {_a!r}")
for _a in ("Yeah.", "Ziva!", "What are you doing?\n- Nothing.", "OK."):
    if _kt(_a) != _a:
        bad.append(f"deep check dropped: {_a!r} -> {_kt(_a)!r}")
from rs.missed import _read_ok as _rok    # a 2-letter answer is a subtitle too ("No." at 00:15:38 of Bonjour)
for _a, _w in (("No.", True), ("Hi!", True), ("OK?", True), ("No", False), ("Xq.", False), ("a.", False)):
    if _rok(_a) != _w:
        bad.append(f"deep check read_ok {_a!r} -> {not _w}")
# a word on a sign / logo is not a cue ("PEAVEY" on an amplifier); a shout in capitals is
for _t, _c, _want in (("PEAVEY", "#b0a0e0", True), ("PEAVEY", "#ffffff", True), ("STOP!", "#ffffff", False),
                      ("HELP ME", "#ffffff", False), ("NO WAY", "#ffffff", False), ("Why?", "#ffffff", False)):
    if pipeline._sign({"text": _t, "color": _c}, "#ffffff") != _want:
        bad.append(f"_sign({_t!r}, {_c}) should be {_want}")
# a film with yellow subtitles: a yellow shout stays
if pipeline._sign({"text": "NO WAY", "color": "#f0e040"}, "#f2e244"):
    bad.append("_sign took a yellow subtitle in a yellow-subtitle film")
# tidy: a piece of a cue lying inside it goes; a cue in another colour is marked
_cs = [{"id": 1, "a": 100, "b": 150, "pos": "bottom", "text": "You're gonna wake up my brain!", "color": "#ffffff"},
       {"id": 2, "a": 106, "b": 114, "pos": "bottom", "text": "You're gonna wake", "color": "#ffffff"},
       {"id": 3, "a": 200, "b": 260, "pos": "bottom", "text": "Hello there.", "color": "#ffffff"},
       {"id": 4, "a": 300, "b": 340, "pos": "bottom", "text": "Goodbye.", "color": "#fefefe"},
       {"id": 5, "a": 900, "b": 990, "pos": "bottom", "text": "An Evanstone Films\nPRODUCTION", "color": "#e0b040"}]
_rm = []
pipeline.tidy(_cs, _rm, log=lambda *a: None)
if [c["id"] for c in _cs] != [1, 3, 4, 5] or [r["why"] for r in _rm] != ["inner"]:
    bad.append(f"tidy kept/removed the wrong cues: {[c['id'] for c in _cs]} {_rm}")
if not _cs[-1].get("odd_colour") or any(c.get("odd_colour") for c in _cs[:-1]):
    bad.append("tidy: the gold logo cue should be (and only it) marked odd_colour")
# the same subtitle cut in two (lost for a few frames, the gap read and the first lengthened): one cue
_cs = [{"id": 1, "a": 100, "b": 129, "pos": "bottom", "text": "Which one, Abir or Adir?", "segs": [1]},
       {"id": 2, "a": 131, "b": 177, "pos": "bottom", "text": "Which one, Abir or Adir?", "segs": [2]},
       {"id": 3, "a": 182, "b": 240, "pos": "bottom", "text": "Doesn't matter.", "segs": [3]},
       {"id": 4, "a": 300, "b": 330, "pos": "bottom", "text": "Yes.", "segs": [4]},
       {"id": 5, "a": 345, "b": 380, "pos": "bottom", "text": "Yes.", "segs": [5]}]
_rm = []
pipeline.tidy(_cs, _rm, log=lambda *a: None)
if [(c["id"], c["a"], c["b"]) for c in _cs] != [(1, 100, 177), (3, 182, 240), (4, 300, 330), (5, 345, 380)] or [r["why"] for r in _rm] != ["joined"]:
    bad.append(f"tidy join: {[(c['id'], c['a'], c['b']) for c in _cs]} {[r['why'] for r in _rm]}")
# the deep check reads a short gap between two cues (it was stepped over: 1 s steps inside cues)
from rs import missed as _ms0
_fr, _ = _ms0.samples(400, [{"a": 0, "b": 120}, {"a": 132, "b": 300}], 25)
if not any(121 <= f <= 131 for f in _fr):
    bad.append(f"deep check samples skip a short gap: {[f for f in _fr if 100 <= f <= 160]}")
# rolling credits (many short pieces back to back) go; short dialogue does not
_rc = [{"id": 100 + k, "a": 1000 + k * 11, "b": 1000 + k * 11 + 9, "pos": "bottom", "text": f"un7x 7DユN {k}", "conf": 0.6} for k in range(12)]
_dl = [{"id": 1, "a": 100, "b": 112, "pos": "bottom", "text": "Yes.", "conf": 1.0}, {"id": 2, "a": 115, "b": 128, "pos": "bottom", "text": "No.", "conf": 1.0},
       {"id": 3, "a": 130, "b": 200, "pos": "bottom", "text": "Then why?", "conf": 1.0}]
_cs2 = _dl + _rc; _rm2 = []
pipeline.tidy(_cs2, _rm2, log=lambda *a: None, fps=25)
if [c["id"] for c in _cs2] != [1, 2, 3] or len([r for r in _rm2 if r["why"] == "credits"]) != 12:
    bad.append(f"rolling credits: {[c['id'] for c in _cs2]} {[r['why'] for r in _rm2]}")
# the gap of a cue cut in two is read with nothing painted over (white letters on a white shirt look like a sign)
from rs import missed as _ms1, vio as _vio1
_orig_rf = _vio1.run_from
_vio1.run_from = lambda path, f, n, info: ((f + k, None) for k in range(int(n)))  # no picture: the reader decides
_calls = []
def _ta(fr, r, y0, y1, raw=False):
    _calls.append(raw)
    return ("Which one, Abir or Adir?" if raw else ""), None
_cb = [{"id": 1, "a": 100, "b": 119, "pos": "bottom", "text": "Which one, Abir or Adir?"},
       {"id": 2, "a": 131, "b": 177, "pos": "bottom", "text": "Which one, Abir or Adir?"},
       {"id": 3, "a": 182, "b": 240, "pos": "bottom", "text": "Doesn't matter."}]
_br = _ms1.bridge([], _cb, "x.mp4", 25, {"b": ({"id": "b", "pos": "bottom"}, 0, 10)}, [{"id": "b", "pos": "bottom"}], _ta,
                  log=lambda *a: None, info={})
_vio1.run_from = _orig_rf
if len(_br) != 1 or _br[0]["cue"] != 1 or _br[0]["fix_b"] != 129 or not all(_calls):
    bad.append(f"bridge: {_br} {_calls}")
# ... and by the letters' pixels alone: the same white fill in the gap (the reader reads nothing there)
import numpy as _np1
_pic = _np1.zeros((20, 60, 3), _np1.uint8); _pic[8:12, 10:50] = 250
_vio1.run_from = lambda path, f, n, info: ((f + k, _pic) for k in range(int(n)))
_br2 = _ms1.bridge([], _cb, "x.mp4", 25, {"b": ({"id": "b", "pos": "bottom", "v_fill": 240}, 0, 20)}, [{"id": "b", "pos": "bottom"}],
                   lambda fr, r, y0, y1, raw=False: ("", None), log=lambda *a: None, info={})
_pic2 = _np1.zeros((20, 60, 3), _np1.uint8)     # gap empty: no join
_vio1.run_from = lambda path, f, n, info: ((f + k, _pic if f + k in (119, 131) else _pic2) for k in range(int(n)))
_br3 = _ms1.bridge([], _cb, "x.mp4", 25, {"b": ({"id": "b", "pos": "bottom", "v_fill": 240}, 0, 20)}, [{"id": "b", "pos": "bottom"}],
                   lambda fr, r, y0, y1, raw=False: ("", None), log=lambda *a: None, info={})
_vio1.run_from = _orig_rf
if len(_br2) != 1 or _br3:
    bad.append(f"bridge by pixels: {_br2} / empty gap {_br3}")
# English as subtitles write it
for _a, _b in (("You re late", "You're late"), ("I don t know", "I don't know"), ("Il ask you", "I'll ask you"),
               ("-l heard.", "- I heard."), ("I feel ill", "I feel ill"), ("What s up?", "What's up?")):
    if _v.clean(_a) != _b:
        bad.append(f"english: {_a!r} -> {_v.clean(_a)!r}")
# Claude over the whole film (ask mocked): fixes a cue the readings agreed on only when sure and close; else review
import tempfile as _tf
from rs import claude as _cl
_dd = _tf.mkdtemp(); os.makedirs(os.path.join(_dd, "crops")); open(os.path.join(_dd, "crops", "x.jpg"), "wb").write(b"x")
_cc = [{"id": 1, "text": "I lave you.", "conf": 1, "review": False, "img": "x.jpg", "cands": [{"engine": "paddle", "text": "I lave you."}]},
       {"id": 2, "text": "Good night.", "conf": 1, "review": False, "img": "x.jpg", "cands": [{"engine": "paddle", "text": "Good night."}]},
       {"id": 3, "text": "See you.", "conf": 1, "review": False, "img": "x.jpg", "cands": [{"engine": "paddle", "text": "See you."}]}]
_ans = {1: {"text": "I love you.", "sure": True}, 2: {"text": "Good night.", "sure": True}, 3: {"text": "See you, Moti.", "sure": False}}
_cl.ask = lambda key, img, c, b, a, lang, model=None: _ans[c["id"]]
_cl.check(_dd, _cc, {"claude_key": "k"}, log=lambda *a: None, only=[1, 2, 3])
if _cc[0]["text"] != "I love you." or not _cc[0].get("claude_fix") or _cc[1].get("review") or not _cc[2]["review"] \
        or _cc[2]["text"] != "See you.":
    bad.append(f"claude over all: {[(c['text'], c.get('review'), c.get('claude_fix')) for c in _cc]}")
# a cue marked only for its colour: Claude sure it is a subtitle (and close) clears it; "scene" does not
_cc2 = [{"id": 4, "text": "Do you have\na high school diploma? -Yes.", "conf": 0.81, "review": True, "odd_colour": True, "img": "x.jpg",
         "cands": [{"engine": "paddle", "text": "Do you have\na high school diploma? -Yes."}]},
        {"id": 5, "text": "An Evanstone Films\nPRODUCTION", "conf": 0.95, "review": True, "odd_colour": True, "img": "x.jpg",
         "cands": [{"engine": "paddle", "text": "An Evanstone Films\nPRODUCTION"}]}]
_ans2 = {4: {"text": "Do you have\na high school diploma? -Yes.", "sure": True, "scene": False},
         5: {"text": "An Evanstone Films\nPRODUCTION", "sure": True, "scene": True}}
_cl.ask = lambda key, img, c, b, a, lang, model=None: _ans2[c["id"]]
_cl.check(_dd, _cc2, {"claude_key": "k"}, log=lambda *a: None)
if _cc2[0]["review"] or _cc2[0].get("odd_colour") or not _cc2[1]["review"]:
    bad.append(f"claude vs odd colour: {[(c['text'][:12], c['review'], c.get('odd_colour'), c.get('claude_scene')) for c in _cc2]}")
# lines in another script / gibberish next to real words are taken out; names stay
_c = [{"id": i, "text": t, "conf": 1, "cands": []} for i, t in enumerate(
    ["What do you think? 12790n\n- Never seen anything like it.\n?9n nxsinmisn xinnn", "Yehoshua Eldad,\nnice to meet you.",
     "Go home.\nשאלה מספר 12"] + ["Good night, see you tomorrow."] * 20)]
_f = {c["id"]: c["text"] for c in pipeline.lang_filter(_c, "auto")}
if _f.get(0) != "What do you think?\n- Never seen anything like it." or _f.get(1) != "Yehoshua Eldad,\nnice to meet you." or _f.get(2) != "Go home.":
    bad.append(f"language filter: {_f.get(0)!r} {_f.get(1)!r} {_f.get(2)!r}")

# the deep check finds a subtitle the cues do not have (one taken out on purpose)
if not he:
    from rs import missed as _ms, ocr as _o2
    _info = project.load(d)["info"]; _regs = project.load(d)["regions"]
    _gone = [c for c in cues if c["pos"] == "bottom" and len(vote.key(c["text"])) > 6][1]
    _rest = [c for c in cues if c is not _gone]
    _sp = _ms.check(clip, _info, _regs, _rest, d, _o2.engine("paddle", "auto", "small", False), log=print,
                    n=project.load(d).get("n_frames"))
    _hit = [m for m in _sp if m["why"] == "add" and vote.sim(m["text"], _gone["text"]) >= 0.6]
    if not _hit or abs(_hit[0]["fix_a"] - _gone["a"]) > 3 or abs(_hit[0]["fix_b"] - _gone["b"]) > 3:
        bad.append(f"deep check did not add the left-out cue {_gone['text']!r} at {_gone['a']}-{_gone['b']}: "
                   f"{[(m['why'], m['text'], m.get('fix_a'), m.get('fix_b')) for m in _sp]}")
    # a cue that ends a second too early is lengthened to its real end
    import copy as _cp
    _short = _cp.deepcopy(cues)
    _tgt = max([c for c in _short if c["pos"] == "bottom" and c["id"] != _gone["id"]], key=lambda c: c["b"] - c["a"])
    _real_b = _tgt["b"]; _tgt["b"] -= max(10, (_tgt["b"] - _tgt["a"]) // 2)
    _sp2 = _ms.check(clip, _info, _regs, _short, d, _o2.engine("paddle", "auto", "small", False), log=print,
                     n=project.load(d).get("n_frames"))
    _t = [m for m in _sp2 if m["why"] == "time" and m["cue"] == _tgt["id"]]
    if not _t or abs(_t[0]["fix_b"] - _real_b) > 3:
        bad.append(f"deep check did not lengthen the cut cue to {_real_b}: {[(m['why'], m.get('cue'), m.get('fix_b')) for m in _sp2]}")

# a run that stops (the computer restarted) goes on from where it got to and ends the same as a run that did not
from rs import ckpt as _ck
if os.path.exists(_ck.path(d)):
    bad.append("a finished run left resume.pkl behind")
os.environ["RS_CKPT_SEC"] = "0"
class _Stop(Exception):                     # like the app's Cancelled
    pass
_Stop.__name__ = "Cancelled"
def _stopped_at(when):
    cur = [""]
    def st(n, a, b):
        cur[0] = n
    def pg(x):
        if when(cur[0], x):
            raise _Stop()
    try:
        pipeline.run(d, s, stage=st, prog=pg, resume=False)
    except _Stop:
        pass
    k = _ck.load(d)
    return k["step"] if k else None
def _same(a_, b_):
    return [(c["a"], c["b"], c["text"]) for c in a_["cues"]] == [(c["a"], c["b"], c["text"]) for c in b_["cues"]]
for _name, _when, _want in (("reading", lambda n, x: n.startswith("קורא") and x > 0.4, "read"),
                            ("deep check", lambda n, x: n.startswith("בדיקה עמוקה") and x > 0.3, "deep")):
    if he and _want != "read":
        continue
    _step = _stopped_at(_when)
    if _step != _want:
        bad.append(f"stop in {_name}: saved step {_step!r}, wanted {_want!r}")
        continue
    _logs = []
    _again = pipeline.run(d, s, log=_logs.append)
    if not any("ממשיך את הריצה שנעצרה" in x for x in _logs):
        bad.append(f"stop in {_name}: the next run did not resume ({_logs[:3]})")
    if not _same(_again, data):
        bad.append(f"stop in {_name}: resumed run differs: {[(c['a'], c['b'], c['text']) for c in _again['cues']]}")
    if os.path.exists(_ck.path(d)):
        bad.append(f"stop in {_name}: resume.pkl left after the resumed run")
# other settings: the saved state is not used
_stopped_at(lambda n, x: n.startswith("קורא") and x > 0.4)
if _ck.load(d, _ck.key(project.load(d), dict(pipeline.DEFAULTS, **dict(s, sens=0.9)))):
    bad.append("a stopped run would resume with other settings")
_ck.clear(d)
os.environ.pop("RS_CKPT_SEC", None)

# picking frames from a long film: many ranges go to ffmpeg in a file (too long for the Windows command line)
from rs import vio
import numpy as np
want = [(f, f) for f in range(2, 410, 2)]
info = pj["info"]
A = {i: fr for i, fr in vio.frames_at(clip, info["width"], info["height"], want)}
B = {i: fr for i, fr in vio.frames_at(clip, info["width"], info["height"], want, inline=5)}
if set(A) != set(B) or any(np.abs(A[k].astype(int) - B[k].astype(int)).mean() >= 1 for k in A):
    bad.append("frames_at with the filter in a file gives other frames")
# the same at the scale of a feature film's cues (thousands of ranges, a long expression)
import subprocess, tempfile, os as _os
lc = _os.path.join(tempfile.gettempdir(), "rs_long.mp4")
subprocess.run([vio.FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=24", "-frames:v", "40000",
                "-c:v", "libx264", "-preset", "ultrafast", "-g", "250", lc], check=True)
many = sorted({(f, f) for s in range(0, 39900, 19) for f in (s, s + 6, s + 12)})
try:
    nget = sum(1 for _ in vio.frames_at(lc, 160, 90, many))
    print("long pick:", nget, "of", len(many))
    if nget != len(many):
        bad.append(f"long pick gave {nget} of {len(many)}")
except Exception as e:
    bad.append(f"long pick failed: {e}")
# the page's scripts must at least parse (a "//" comment in a one-line statement ate the rest of showSteps -
# "pc is not defined" on every poll, 2026-12-16)
import shutil as _sh, subprocess as _sp
if _sh.which("node"):
    _js = ("const fs=require('fs');const h=fs.readFileSync(process.argv[1],'utf8');"
           "for(const m of h.matchAll(/<script>([\\s\\S]*?)<\\/script>/g)){new Function(m[1])}")
    _r = _sp.run(["node", "-e", _js, os.path.join(os.path.dirname(__file__), "..", "rs", "ui", "index.html")],
                 capture_output=True, text=True)
    if _r.returncode:
        bad.append("ui script: " + _r.stderr[-400:])

if bad:
    print("FAIL:\n  " + "\n  ".join(bad))
    sys.exit(1)
print("SELFTEST OK")
