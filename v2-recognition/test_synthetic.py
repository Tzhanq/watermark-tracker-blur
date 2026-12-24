#!/usr/bin/env python3
"""合成验证：移动/跳变/低对比白字灰底/半透明/遮挡只剩偏旁，逐帧统计正确框是否被包含。
命中标准：任一候选框与真值框 IoU>=0.35。另报每帧平均误报候选数。"""
import json
import os
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recognize import Recognizer, Candidate, iou

W, H = 640, 360
TEXT = "青青草原"
FONT = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 36)
_tmp = ImageDraw.Draw(Image.new("RGB", (10, 10)))
_bb = _tmp.textbbox((0, 0), TEXT, font=FONT)
TW, TH = _bb[2] - _bb[0], _bb[3] - _bb[1]
OX, OY = -_bb[0], -_bb[1]  # 绘制偏移，使框紧贴字形


def background(rng, kind="busy"):
    if kind == "grey":
        base = np.full((H, W, 3), rng.integers(195, 225), np.uint8)
        return base
    # 忙碌背景：渐变 + 随机色块/圆
    top = rng.integers(40, 180, 3); bot = rng.integers(40, 180, 3)
    img = np.linspace(top, bot, H).astype(np.uint8)[:, None, :].repeat(W, 1).copy()
    pil = Image.fromarray(img[:, :, ::-1].copy())
    d = ImageDraw.Draw(pil)
    for _ in range(14):
        x, y = rng.integers(0, W), rng.integers(0, H)
        r = rng.integers(20, 110)
        c = tuple(int(v) for v in rng.integers(30, 220, 3))
        if rng.random() < 0.5:
            d.ellipse([x - r, y - r, x + r, y + r], fill=c)
        else:
            d.rectangle([x, y, x + r, y + r // 2], fill=c)
    return np.array(pil)[:, :, ::-1].copy()


def draw_watermark(frame_bgr, x, y, color=(255, 255, 255), alpha=1.0):
    pil = Image.fromarray(frame_bgr[:, :, ::-1].copy()).convert("RGBA")
    layer = Image.new("RGBA", pil.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.text((x + OX, y + OY), TEXT, font=FONT, fill=color + (int(255 * alpha),))
    pil.alpha_composite(layer)
    return np.array(pil.convert("RGB"))[:, :, ::-1].copy()


def make_scenarios(n=6):
    rng = np.random.default_rng(42)
    sc = {}
    # 移动
    frames = []
    for i in range(n):
        x, y = 40 + i * 55, 40 + i * 32
        frames.append((draw_watermark(background(rng), x, y), (x, y, TW, TH)))
    sc["移动"] = frames
    # 跳变
    frames = []
    spots = [(30, 30), (430, 280), (430, 30), (30, 280), (240, 150), (60, 160)]
    for i in range(n):
        x, y = spots[i % len(spots)]
        frames.append((draw_watermark(background(rng), x, y), (x, y, TW, TH)))
    sc["瞬间跳变"] = frames
    # 低对比：白字灰底 / 白字近白底
    frames = []
    for i in range(n):
        x, y = 60 + i * 60, 120 + (i % 3) * 60
        bg = background(rng, "grey")
        frames.append((draw_watermark(bg, x, y, (255, 255, 255)), (x, y, TW, TH)))
    sc["低对比白字灰底"] = frames
    # 半透明 alpha 0.35 / 0.2 交替
    frames = []
    for i in range(n):
        x, y = 380 - i * 45, 50 + i * 38
        a = 0.35 if i % 2 == 0 else 0.2
        frames.append((draw_watermark(background(rng), x, y, (255, 255, 255), a),
                       (x, y, TW, TH)))
    sc["半透明0.35/0.2"] = frames
    # 遮挡：只剩第三字「草」的上半（艹），其余全盖住
    frames = []
    for i in range(n):
        x, y = 80 + i * 50, 90 + i * 28
        fr = draw_watermark(background(rng), x, y)
        cell = TW / len(TEXT)
        occ = (70, 70, 70)
        cv2.rectangle(fr, (x - 6, y - 6), (int(x + 2 * cell), y + TH + 6), occ, -1)
        cv2.rectangle(fr, (int(x + 3 * cell), y - 6), (x + TW + 6, y + TH + 6), occ, -1)
        cv2.rectangle(fr, (int(x + 2 * cell), int(y + TH * 0.45)),
                      (int(x + 3 * cell), y + TH + 6), occ, -1)
        frames.append((fr, (x, y, TW, TH)))
    sc["遮挡只剩偏旁"] = frames
    return sc


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    scenarios = make_scenarios(n)
    if len(sys.argv) > 2:
        scenarios = {k: v for k, v in scenarios.items() if sys.argv[2] in k}
    # 首帧模板：清晰帧，水印在 (40,40)
    rng = np.random.default_rng(7)
    first = draw_watermark(background(rng), 40, 40)
    rec = Recognizer(TEXT, (40, 40, TW, TH), first, det_limit=640)
    print(f"字框 {TW}x{TH}，模板数 {len(rec.templates)}，引擎 {list(rec.engines)}", flush=True)
    txt, conf = rec.first_frame_ocr(first)
    print(f"首帧OCR: {txt!r} conf={conf:.3f}", flush=True)

    report = {}
    for name, frames in scenarios.items():
        hits = 0; false_cands = 0; statuses = {}
        details = []
        t0 = time.time()
        for i, (fr, gt) in enumerate(frames):
            status, cands = rec.recognize_frame(fr)
            gt_c = Candidate(gt[0], gt[1], gt[2], gt[3], 1, "gt")
            best_iou = max((iou(c, gt_c) for c in cands), default=0.0)
            hit = best_iou >= 0.35
            hits += hit
            false_cands += sum(1 for c in cands if iou(c, gt_c) < 0.35)
            statuses[status] = statuses.get(status, 0) + 1
            details.append(dict(frame=i, gt=[int(v) for v in gt], hit=bool(hit),
                                best_iou=round(best_iou, 3), status=status,
                                cands=[dict(x=round(c.x), y=round(c.y), w=round(c.w),
                                            h=round(c.h), score=c.score,
                                            source=c.source, text=c.matched_text)
                                       for c in cands]))
            print(f"[{name}] 帧{i} gt={gt} hit={hit} bestIoU={best_iou:.2f} "
                  f"status={status} 候选={len(cands)}", flush=True)
        report[name] = dict(frames=len(frames), hits=hits,
                            avg_false=round(false_cands / len(frames), 2),
                            statuses=statuses, sec=round(time.time() - t0, 1),
                            details=details)
        print(f"== {name}: {hits}/{len(frames)} 命中，平均误报候选 "
              f"{report[name]['avg_false']}/帧，{report[name]['sec']}s", flush=True)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "synthetic_result.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1, default=lambda o: int(o))
    print("结果已写", out)


if __name__ == "__main__":
    main()
