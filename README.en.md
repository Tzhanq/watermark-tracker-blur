<p align="center"><img src="docs/icons/icon-final.png" width="128" alt="App icon"></p>

<h1 align="center">Video Watermark Tracking Blur</h1>

<p align="center"><a href="README.md">中文</a> &nbsp;|&nbsp; <b>English</b></p>

<p align="center">📧 联系邮箱 / Contact: <a href="mailto:tzhanq@126.com">tzhanq@126.com</a></p>

> [!CAUTION]
> **📌 Built for personal needs: this software is custom-built for one person's real use, chasing extreme recognition accuracy with no regard for size and no slimming down. It is large because it bundles several large models and a complete runtime — in exchange, you just unzip it and run it, with nothing else to download, install or configure.**

> [!WARNING]
> **⚠ Note:** Currently provided as a Windows 64-bit portable package (unzip and run) and a 64-bit installer (latest on Releases); other platforms are untested. No 32-bit build: the recognition dependencies onnxruntime and OpenCV have no Windows 32-bit builds, so a 32-bit install could not recognise anything. v1 has a known recognition-accuracy problem on real videos (it can lock onto the wrong place for seconds); v2 is released (see Download) with the recognition design below; still check the anomaly list frame by frame.

> [!WARNING]
> **ⓘ Maintainer wanted:** The author maintains this irregularly; updates may be a long time apart. Contributions are welcome: fork and open a Pull Request, or email tzhanq@126.com to be added as a collaborator.

## Download

Pick one from [Releases](https://github.com/Tzhanq/watermark-tracker-blur/releases); FFmpeg is bundled:

1. **Portable 64-bit** (`*-portable.zip`): unzip and run, no install.
2. **Installer 64-bit** (`*-setup-x64.exe`): installs per-user, no admin rights needed, with desktop shortcut and uninstaller.

No 32-bit build: onnxruntime and OpenCV have no Windows 32-bit builds, so recognition would not work.

## What it does

When a fixed-text watermark moves at a steady speed or instantly jumps elsewhere, it boxes the whole watermark in every frame and exports a blurred copy. Region blur only, not AI inpainting. Rule: rather over-box than miss.

## How to use

1. Drag a video in, or click Select Video.
2. Drag a box around the full watermark; the text is recognised on release — check or edit it.
3. Pick a recognition mode and click Start.
4. Scrub through frames, fix anomalies, click Export.

## Interface

![Software interface](docs/UI草稿-v26.png)

## Features

| Feature | How to use |
|---|---|
| Three modes | Dropdown: Template only (zero OCR) / Hybrid (default, template + OCR correction) / OCR only; last choice remembered |
| OCR passes | Dropdown 1–5; more passes, slower and surer; off in Template mode |
| Max boxes per frame | Dropdown 1–5, default 1; extra boxes only where several places look like the watermark. Uncertain jump frames may show predicted + new position |
| Locked box size | Automatic boxes keep your first box size; manual edits win |
| Partial inference | One character, half a character or one radical still infers the full box; mirrored/flipped text matches too |
| Backtracking segments | Follows the uniform-speed trajectory; whole-frame search only when lost, then backtracks to the last accurate frame, dual-boxing the frames in between |
| Small-text blob | When tiny text blurs into a blob, the moving blob is boxed without forcing per-character reading |
| Anomaly list | Right panel: orange = low score/predicted (deletable), red = unrecognised (must fix); click to jump to that frame |
| Delete boxes | Click + Delete, right-click, or button; Delete All False Positives removes orange only; Ctrl+Z undo |
| Manual correction | Fix one frame, pick range (±10/20 frames, ±1/1.5/2/3 s) and direction (forward/backward/both), click Start Correction to re-recognise that range, same as Start |
| Start / Pause / Stop | Pause to preview recognised frames; Stop keeps what is done |
| Preview keys | Space play/pause, Left/A −1 s, Right/D +1 s (hold for 2×), comma/period frame step, wheel zoom, Space+drag pan |
| Preview speed | Dropdown frame-by-frame / 0.25–3.0×, default 1.0 |
| Blur controls | Padding, strength, feathering, corner radius sliders; blur shows live only while adjusting on the first frame, other preview frames show the box only, export blurs every frame |
| Export | Container MP4/MKV/MOV, codec H.264/H.265, bitrate follow-source or fixed quality; original resolution/fps; filename = first five characters + "-模糊"; never overwrites |
| Log | Single append-only `运行日志.txt` next to the program for diagnosis |

## Test report (real videos)

VM (1.5 cores) figures; real-machine speed per log. No per-frame ground truth, no claim of perfection.

1. **Ultimate extreme test** (34 frames, very faint + jumps): boxed on the watermark every frame, including dual-box transition frames.
2. **Small-text video** (1292 frames, full run): Template 1256 normal / 36 suspected, max ~131 ms/frame (VM).
3. **Final test video** (163 frames, full run): all three modes 154 normal / 9 suspected (dual-box transitions), box follows the watermark after scene cuts.

![Ultimate extreme test, frame by frame](docs/evidence-ultimate/template-v27-sheet.png)

![Small-text video, inaccurate frames](docs/evidence-small-v30/small-bad.png)

![Final test video, suspected/transition frames](docs/evidence-final-v2/bad-frames.png)

## Limitations

1. Horizontal fixed-text watermarks; large rotation unsupported.
2. OCR-only mode is slower; Hybrid is the recommended default.
3. Export is a blur block following the watermark, not seamless removal.

## Licence

Code MIT, see [LICENSE](LICENSE). Bundled FFmpeg is GPL v3, licence included in the package.
