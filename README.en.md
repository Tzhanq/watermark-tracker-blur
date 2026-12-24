# Video Watermark Tracking Blur

<p align="center"><a href="README.md">中文</a> &nbsp;|&nbsp; <b>English</b></p>

<p align="center">📧 联系邮箱 / Contact: <a href="mailto:tzhanq@126.com">tzhanq@126.com</a></p>

> [!CAUTION]
> **📌 Built for personal needs: this software is custom-built for one person's real use, chasing extreme recognition accuracy with no regard for size and no slimming down. It is large because it bundles several large models and a complete runtime — in exchange, you just unzip it and run it, with nothing else to download, install or configure.**

> [!WARNING]
> **⚠ Note:** Currently provided as a Windows 64-bit portable package (latest on Releases) (unzip and run, no install); other platforms are untested. v1 has a known recognition-accuracy problem on real videos (it can lock onto the wrong place for seconds); v2 is released (see Download) with the recognition design below; still check the anomaly list frame by frame.

> [!WARNING]
> **ⓘ Maintainer wanted:** The author maintains this irregularly; updates may be a long time apart. Contributions are welcome: fork and open a Pull Request, or email tzhanq@126.com to be added as a collaborator.

## Download

Portable package first (zip, unzip and run, FFmpeg bundled alongside — nothing else to download or configure): [Releases](https://github.com/Tzhanq/watermark-tracker-blur/releases)

An installer may follow after the portable package is confirmed.

## Introduction

For fixed-text watermarks (the text never changes, like a person's name) that move around the video or instantly jump to a different place: recognises the watermark position in every frame and exports a new video with the whole watermark region blurred. Region blur only, not AI inpainting removal.

v2 puts **recognition accuracy above everything**: rather over-box than miss one. Package size and memory use are unrestricted — hundreds of MB or several GB are fine if the result is better.

![v2 interface draft (confirmed)](docs/UI草稿-v21.png)

Above: the confirmed v2 interface draft — controls on the left, preview and scrub bar in the centre, anomaly frame list on the right.

## v2 recognition design

v1 used template matching plus local tracking and could lock onto the wrong place on real videos. v2 recognises every frame independently over the full frame, with several layers backing each other up:

- **PP-OCRv6 medium** (server-tier text detection + recognition) as the primary model, with **PP-OCRv5_server** as a second opinion; candidates from either are kept.
- **First-frame template matching** at whole-character and radical sub-block level. One recognised character, one radical, or even a few strokes is enough to infer the full string box and blur the whole region.
- **Multi-enhancement**: original, inverted, contrast-stretched and edge versions are recognised separately and merged, so white text on grey — or on white with only a slight colour difference — is still found.
- **Rather over-box than miss**: every candidate in a frame is blurred; an extra wrong box is acceptable, a missed correct box is not.
- **Recognise first, export later**: scrub through frames to check boxes before exporting, or tick "export right after recognition" to do it in one go.
- **Graded anomalies**: unrecognised frames are marked in red (severe) and listed for click-to-jump manual fixing; suspected false positives are orange and deletable. Export is blocked while red anomalies remain.
- **First-frame OCR** fills in the watermark text automatically for checking, no typing needed.
- **Preview transport**: previous/next second, previous/next frame, play/pause; padding, strength, feathering and corner radius preview live on the current frame.
- **Output filename** defaults to the first five characters of the original name plus "-模糊" (blurred).

## Three recognition modes (dropdown, last choice remembered)

| Mode | Description |
|---|---|
| Template only | Zero OCR. Whole-string / per-character / radical templates from the boxed pixels; any character, any radical, mirrored or flipped text can match |
| Hybrid (default) | Template positioning per frame + OCR first-frame reading and spot-check correction |
| OCR only | Text recognition only; OCR passes 1–5 selectable |

Shared rules: every frame gets a box; max boxes per frame 1–5 (default 1); automatic box size follows the first user-drawn box, manual edits override; low-confidence frames are reported as anomalies; manual fixes can re-box ±0.3–3 s forward/backward/both; start/pause/stop, drag-and-drop loading, append-only run log.

## Test report (real videos)

Measured on a throttled 1.5-core VM (recognition time); on the user's Windows machine template/hybrid averaged about 28–29 ms/frame. No per-frame manual ground truth was annotated, so no claim of every frame being perfect; sampled frames were checked visually.

### Original video (1440×1080, 792 frames, box 129×46)

| Mode | Hit | Suspected | Unrecognized | Avg ms/frame | Max ms/frame |
|---|---|---|---|---|---|
| Template | 792/792 | 0 | 0 | 38.1 | 130.0 |
| Hybrid (OCR 3 passes) | 792/792 | 0 | 0 | 37.9 | 205.4 |
| OCR only (3 passes) | 706/792 | 86 | 0 | 800.2 | 1376.8 |

![Original video 19–25s template samples](docs/evidence-v25/template-19-25s.png)

### Test video 2 (1440×1080, 30fps, 95 frames, moving watermark with cuts, box 95×32)

| Mode | Hit | Suspected | Unrecognized | Avg ms/frame | Max ms/frame |
|---|---|---|---|---|---|
| Template | 95/95 | 0 | 0 | 30.5 | 91.8 |
| Hybrid (OCR 3 passes) | 95/95 | 0 | 0 | 34.9 | 145.7 |
| OCR only (3 passes) | 79/95 | 16 | 0 | 748.0 | 1294.0 |

![Test 2 template samples](docs/evidence-test2/template-sheet.png)

![Test 2 hybrid samples](docs/evidence-test2/hybrid-sheet.png)

![Test 2 OCR samples](docs/evidence-test2/ocr-sheet.png)

Conclusion: template and hybrid hit every frame on both real videos with one locked-size box per frame; OCR-only is clearly weaker in speed and suspected rate, disclosed honestly. Hybrid is the recommended default.

## v1 features (current download)

### Tracking

- **Fixed-text watermark**: enter the watermark text, drag a box around the full watermark on one frame; the box is split into per-character cells, each character gets its own template, matching and confidence.
- **Moving**: local search follows smooth movement.
- **Instant jumps**: when the watermark teleports with no continuity, the same frame it is lost triggers a full-frame per-character re-search; the box jumps straight to the new place with no sliding transition, and blur at the old place is removed in the same frame.
- **Only one character recognisable**: when background colour changes hide the rest, the full string box is inferred from that character's index and cell size, and the whole region is blurred — not just the recognised character.
- **Semi-transparent watermarks**: normalised matching with high-pass preprocessing, robust to brightness offset and contrast scaling; template samples from different backgrounds are collected on high-confidence frames; weak per-character evidence is combined by joint layout scoring.
- **Backfill and uncertainty marking**: if no character is recognisable on the jump frame, later frames' new position is used to backfill it; frames that still cannot be located are listed as uncertain segments instead of being silently skipped.

### Blur

- **Tracking-region blur**: the blur box follows the watermark; padding is adjustable (padding never feeds back into positioning, so the box does not grow over time) and blur strength is adjustable.

### Output

- **Original resolution and frame rate**, bt709 colour tags.
- **Default MP4 + H.264** (libx264, crf 18); choose .mkv / .mov by changing the output extension.
- **Audio**: MP4/MOV-compatible codecs (aac/mp3 etc.) are copied as-is, incompatible ones (opus/vorbis etc.) are transcoded to AAC; MKV copies as-is.
- **Odd width/height keeps the original resolution** (yuv444p; some hardware/players may not support it).
- Never overwrites the input file or an existing output file.

### Review

- **Frame-by-frame review**: solid outline = recognised character, dashed = inferred part.
- **Uncertain segment list**: frame ranges that were not tracked and not blurred are listed explicitly for manual checking.

## Usage

1. Unzip the portable package and run the program.
2. Import a video and drag a box around the full watermark text on a frame where it is clearly visible.
3. Enter the watermark text, adjust blur padding and strength, confirm the output path.
4. Click Start and wait; check any listed uncertain segments manually.

Command line (same pipeline as the GUI):

```
watermark-tracker-blur process --input video.mp4 --text 狂炫 --box x,y,w,h
```

## Known limitations

- This is tracking-region blur, not AI inpainting removal: the result is a blurred region that follows the watermark.
- Very low watermark opacity makes tracking unreliable: in synthetic tests alpha ≈ 0.2 tracked reliably, ≈ 0.12 started to mistrack, ≈ 0.08 mostly failed (the real limit depends on the background). A frame where the whole string blends completely into the background cannot be located and lands in the uncertain list.
- v1 does not support partial matching for half-occluded characters; v2 handles occlusion at radical level.
- The watermark must be fixed horizontal text; scaling is handled by multi-scale re-search, large rotation is not supported.

## License

Project code is MIT licensed, see [LICENSE](LICENSE).

The portable package bundles FFmpeg (Windows x64 static build from gyan.dev, including libx264, GPL v3) with its license text included; FFmpeg source is available at https://ffmpeg.org/download.html .
