# Video Watermark Tracking Blur

<p align="center"><a href="README.md">中文</a> &nbsp;|&nbsp; <b>English</b></p>

<p align="center">📧 联系邮箱 / Contact: <a href="mailto:tzhanq@126.com">tzhanq@126.com</a></p>

> [!WARNING]
> **⚠ Note:** Currently provided as a Windows 64-bit portable package (unzip and run, no install); other platforms are untested. See the Release notes for real-machine verification status.

> [!IMPORTANT]
> **ⓘ Maintainer wanted:** The author maintains this irregularly; updates may be a long time apart. Contributions are welcome: fork and open a Pull Request, or email tzhanq@126.com to be added as a collaborator.

## Download

Portable package first (zip, unzip and run, FFmpeg bundled alongside — nothing else to download or configure): [Releases](https://github.com/Tzhanq/watermark-tracker-blur/releases)

An installer may follow after the portable package is confirmed.

## Introduction

For fixed-text watermarks (the text never changes, like a person's name) that move around the video or instantly jump to a different place: tracks the watermark character by character and exports a new video with the whole watermark region blurred. This first version does tracking-region blur only, not AI inpainting removal.

![Interface](docs/GUI草稿-v1.png)

## Features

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
- Partial matching for half-occluded characters is not supported yet.
- The watermark must be fixed horizontal text; scaling is handled by multi-scale re-search, large rotation is not supported.

## License

Project code is MIT licensed, see [LICENSE](LICENSE).

The portable package bundles FFmpeg (Windows x64 static build from gyan.dev, including libx264, GPL v3) with its license text included; FFmpeg source is available at https://ffmpeg.org/download.html .
