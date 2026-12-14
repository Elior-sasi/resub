# Resub - notes for Claude

Resub turns burned-in (hardcoded) subtitles in a video into an SRT. Windows app in Retitle's design (Premiere-style
panels, Premiere keys), private use. Engine: `rs/` (CLI `python -m rs ocr VIDEO`). App: `rs/app.py` + `rs/ui/index.html`
(CSS copied from Retitle), packaged by `.github/workflows/build.yml` (PyInstaller, Windows, release per push to main,
self-update from this public repo's releases - no token). `tests/selftest.py` must pass.
Live view: pipeline.Live fills app LIVE (counters, a painted frame ~2/s showing the scan's own counted masks (tick snapshot), not a new guess at /api/live.jpg, each cue as soon as all engines read it at /api/live_cues; Surya reads in batches of ~72 pictures so Hebrew cues also arrive live). Edits made during a run are kept in the UI and applied to the final cues by seg id (cue.segs) when it ends.
Trim: project "range" [first, last] frame (I/O in the UI, Ctrl+Shift+X clears) limits regions + scan (ffmpeg trim). Q/W set the selected cue's start/end.

Pipeline (rs/pipeline.py):
1. scan.regions: OCR on ~48 frames -> bottom band (and top band when centred text keeps showing there), letter height, fill brightness. User-drawn regions (project "regions_locked") are kept.
2. scan.scan: every frame, only the bands, small. Ink = bright pixels touching a dark outline/shadow, letter-sized pieces, not part of a wide bright area, in a learned subtitle hue (white/grey/yellow always; region 'hues'), in rows of 2+ pieces. Regions are narrowed to the width where subtitles were seen. Tracks use the "stable" ink (here and in the frame before) so a moving picture is not a change; starts are set back one frame for that. Frame exact. Fades: Track keeps the last 24 band frames and walks out from each cue's edge while its letters are there but fainter (25-90% of full contrast, falling) - fade-in/out frames are counted.
   Timing: project.timing/retime use each frame's real time (packet pts) for variable frame rate videos; export retimes from a/b.
3. Reading: up to 5 frames per cue, each as is, as a cleaned black-on-white version and sharpened 2x (variants o/c/u); PaddleOCR (RapidOCR 3.10, PP-OCRv6 small and medium ship inside (quality auto = medium on the GPU, small on the CPU - medium is ~20x slower on a CPU); v5 language models / v6 medium download to %LOCALAPPDATA%/Resub/models; DirectML GPU via onnxruntime-directml) inline, Surya 0.17.1 in its own Python (rs/surya.py installs it with uv + torch cu126; rs/surya_worker.py over stdin/stdout) in one batch. Hebrew = Surya; Tesseract optional, off by default (tesserocr wheel on Windows, heb+eng tessdata_best fetched in CI into assets/tessdata, weight 0.5 - a tie-breaker; Paddle's boxes only are used to trim crops). Italic = shear >= 0.11 (leaning right only).
4. vote.decide: the reading most others agree with (readings made of real words count x1.3 - rs/words.py, FrequencyWords he/en 50k in assets/words), then a letter-by-letter vote around it (rover); agreement = confidence; < 0.8 = review.
   Optional Claude check (rs/claude.py, API key in settings, model claude-sonnet-5-5): cues marked for review are sent with the picture, the readings and 2 cues of context; its answer is used only if it is close (>=0.5) to some OCR reading; sure + >=0.7 clears review.
   Print-check (rs/render.py): calibrate() finds the installed font + size + outline that draw the agreed cues like the picture (masks m{seg}.png in crops/, project 'style'); refine() re-ranks readings of cues marked for review by chamfer distance of the printed text to the letters (punctuation-only differences ignored). The style feeds the ASS export (srt.render_ass, Ctrl+Alt+M).
5. Same text back to back (picture moving behind) is merged; italic from stroke slant (style.italic), fill colour, top = {\an8}.

Rules: user-facing text in Hebrew, hyphen not em dash, accessible UI (large text, labels, RTL, contrast, reduced motion).
Surya weights are free for personal use only (fine: private use).
