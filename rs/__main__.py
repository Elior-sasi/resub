"""python -m rs                      the app
python -m rs ocr VIDEO [--lang ja] [--out x.srt] [--no-surya]   one video to SRT from the command line"""
import sys, os, json
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def cli():
    import argparse
    ap = argparse.ArgumentParser(prog="resub")
    sub = ap.add_subparsers(dest="cmd")
    o = sub.add_parser("ocr", help="video -> SRT")
    o.add_argument("video")
    o.add_argument("--lang", default=None)
    o.add_argument("--out", default=None)
    o.add_argument("--no-surya", action="store_true")
    o.add_argument("--no-vote", action="store_true")
    o.add_argument("--json", action="store_true", help="print the cues as JSON")
    o.add_argument("--ass", action="store_true", help="also write an .ass in the subtitles' own style")
    a = ap.parse_args()
    if a.cmd != "ocr":
        ap.print_help(); return
    from . import project, pipeline, srt, app
    s = app.settings()
    if a.lang:
        s["lang"] = a.lang
    if a.no_surya:
        s["surya"] = False
    if a.no_vote:
        s["vote"] = False
    d = project.open_video(a.video)
    data = pipeline.run(d, s, stage=lambda n, x, y: print("##", n, flush=True))
    out = a.out or srt.out_path(a.video, overwrite=True)
    srt.write(out, project.retime(d, data["cues"]), tags=s["tags"], colour=s["colour"], rtl_marks=s["rtl_marks"])
    print("saved", out)
    if a.ass:
        pj = project.load(d)
        print("saved", srt.write_ass(out[:-4] + ".ass", data["cues"], pj.get("style"), pj["info"]))
    if a.json:
        print(json.dumps(data["cues"], ensure_ascii=False))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("ocr", "-h", "--help"):
        cli()
    else:
        from .app import main
        main()
