#!/usr/bin/env python3
"""生成合成验证视频 + 真值 JSON。
背景：变化色块+渐变（模拟区域颜色变化）；水印：固定文字，移动/跳变/单字/半透明。
用法：gen_synthetic.py <ffmpeg路径> <输出目录>
"""
import json, os, subprocess, sys
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 640, 360, 25
FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
CELL = 44  # 字格边长


def background(frame_idx):
    img = Image.new("RGB", (W, H))
    px = img.load()
    for y in range(H):
        for x in range(W):
            block = ((x // 80) + (y // 60) + frame_idx // 3) % 4
            base = [(70, 90, 140), (150, 120, 70), (90, 150, 100), (160, 90, 90)][block]
            px[x, y] = tuple(min(255, c + x * 40 // W) for c in base)
    # 一些静态图形干扰（非文字）
    d = ImageDraw.Draw(img)
    d.ellipse([480, 40, 580, 140], fill=(200, 200, 210))
    d.rectangle([40, 240, 180, 320], fill=(60, 60, 70))
    return img


def draw_watermark(img, text, x, y, alpha, visible=None):
    """在 (x,y) 画水印，每字 CELL 见方；visible 为每字是否可见。"""
    font = ImageFont.truetype(FONT_PATH, int(CELL * 0.82))
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    for i, ch in enumerate(text):
        if visible is not None and not visible[i]:
            continue
        cx = x + i * CELL
        # 字形在字格内居中
        bbox = d.textbbox((0, 0), ch, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        tx = cx + (CELL - tw) // 2 - bbox[0]
        ty = y + (CELL - th) // 2 - bbox[1]
        d.text((tx, ty), ch, font=font, fill=(250, 250, 250, int(alpha * 255)))
    img.alpha_composite(overlay)
    return img


def make_case(ffmpeg, outdir, name, text, frames):
    """frames: list of (x, y, alpha, visible_list_or_None)"""
    raw = bytearray()
    truth = []
    for i, (x, y, alpha, visible) in enumerate(frames):
        img = background(i).convert("RGBA")
        draw_watermark(img, text, x, y, alpha, visible)
        raw += img.convert("RGB").tobytes()
        truth.append({"index": i, "x": x, "y": y, "w": CELL * len(text), "h": CELL,
                      "alpha": alpha, "visible": visible})
    out = os.path.join(outdir, name + ".mp4")
    # 带一条正弦音频，验证音频保留
    cmd = [ffmpeg, "-hide_banner", "-v", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-f", "lavfi", "-i", f"sine=frequency=440:duration={len(frames)/FPS:.3f}",
           "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-crf", "16", "-c:a", "aac", "-shortest", out]
    p = subprocess.run(cmd, input=bytes(raw), capture_output=True)
    if p.returncode != 0:
        print("ffmpeg fail", name, p.stderr.decode()[-500:])
        sys.exit(1)
    meta = {"case": name, "text": text, "width": W, "height": H, "fps": FPS,
            "cell": CELL, "initial_box": [truth[0]["x"], truth[0]["y"], truth[0]["w"], truth[0]["h"]],
            "frames": truth}
    with open(os.path.join(outdir, name + ".truth.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"{name}: {len(frames)} frames, text={text}, initial_box={meta['initial_box']}")


def main():
    ffmpeg, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    T = "狂炫"
    # A 平滑移动
    make_case(ffmpeg, outdir, "A_smooth", T,
              [(60 + i * 7, 40 + i * 4, 0.95, None) for i in range(50)])
    # B 右上角 -> 最下角瞬间跳变
    frames = [(W - 2 * CELL - 12, 10, 0.95, None)] * 20 + [(10, H - CELL - 10, 0.95, None)] * 20 \
        + [(W // 2, H // 2, 0.95, None)] * 10
    make_case(ffmpeg, outdir, "B_jump", T, frames)
    # C 部分帧只有一个字可见（交替）+ 跳变只剩一字
    frames = []
    for i in range(30):
        vis = [True, True] if i < 5 else ([False, True] if i % 2 == 0 else [True, False])
        frames.append((80 + i * 6, 120, 0.95, vis))
    frames += [(480, 280, 0.95, [False, True])] * 10
    make_case(ffmpeg, outdir, "C_single_char", T, frames)
    # D 跳变帧全不可见（2 帧），后续帧可见 -> 回补/不确定
    frames = [(W - 2 * CELL - 12, 10, 0.95, None)] * 15 \
        + [(10, H - CELL - 10, 0.95, [False, False])] * 2 \
        + [(10, H - CELL - 10, 0.95, None)] * 15
    make_case(ffmpeg, outdir, "D_invisible_jump", T, frames)
    # E 半透明 alpha 0.35 移动+跳变
    frames = [(60 + i * 7, 50 + i * 4, 0.35, None) for i in range(30)] \
        + [(470, 290, 0.35, None)] * 15
    make_case(ffmpeg, outdir, "E_alpha035", T, frames)
    # F 半透明 alpha 0.2 移动+跳变
    frames = [(60 + i * 7, 50 + i * 4, 0.2, None) for i in range(30)] \
        + [(470, 290, 0.2, None)] * 15
    make_case(ffmpeg, outdir, "F_alpha02", T, frames)
    # G 三字名，移动+单字+半透明混合
    frames = []
    for i in range(40):
        vis = None if i < 10 else [False, True, False]
        frames.append((50 + i * 5, 80 + i * 3, 0.6, vis))
    make_case(ffmpeg, outdir, "G_three_char", "狂炫哥", frames)


if __name__ == "__main__":
    main()
