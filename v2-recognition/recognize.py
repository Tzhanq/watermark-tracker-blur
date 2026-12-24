#!/usr/bin/env python3
"""v2 水印识别：默认混合分层（快路径ROI模板+慢路径逐级+OCR抽查纠偏），宁可多框不可漏。

层（候选全部保留、合并去重，不同位置都留）：
  1. PP-OCRv6 medium 检测+识别（多增强版本各跑一遍）
  2. PP-OCRv5_server 检测+识别复核
  3. 首帧模板匹配：整串 / 整字 / 偏旁子块（左右上下四象限），灰度+高通两版
模板只来自首帧用户框，识别过程不学习、不更新，防跟错后自我强化。
不依赖上一帧位置：每帧全图独立识别，跳变帧当帧定位。

用法：
  recognize.py --input 视频.mp4|图片目录|图片 --text 青青草原 --box x,y,w,h --out result.json
  recognize.py --input 首帧.png --box x,y,w,h --first-frame-ocr   # 只识别首帧框内文字
"""
import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field, asdict

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass

import cv2
import numpy as np
cv2.setNumThreads(max(1, min(4, os.cpu_count() or 1)))

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODELS = {
    "v6_det": os.path.join(HERE, "models", "PP-OCRv6_det_medium.onnx"),
    "v6_rec": os.path.join(HERE, "models", "PP-OCRv6_rec_medium.onnx"),
    "v5_det": os.path.join(HERE, "models", "ch_PP-OCRv5_det_server.onnx"),
    "v5_rec": os.path.join(HERE, "models", "ch_PP-OCRv5_rec_server.onnx"),
}

# 偏旁/部件映射：目标字 -> 可被 OCR 单独读出的部件字。
# 只覆盖常见字；不在表里的字靠模板子块层兜底。
COMPONENTS = {
    "青": ["月", "龶"], "草": ["艹", "早", "日", "十"], "原": ["厂", "泉", "白", "小"],
    "小": ["小"], "阳": ["阝", "日", "旦"], "果": ["日", "木", "田"], "鲜": ["鱼", "羊"],
    "狂": ["犭", "王"], "炫": ["火", "玄"], "水": ["水", "氵"], "印": ["卩"],
    "视": ["礻", "见"], "频": ["步", "页"], "号": ["口", "一"], "名": ["夕", "口"],
    "字": ["宀", "子"], "文": ["文"], "天": ["天", "大"], "地": ["土", "也"],
    "山": ["山"], "川": ["川"], "风": ["风"], "月": ["月"], "星": ["日", "生"],
    "云": ["云", "二"], "雨": ["雨"], "雪": ["雨", "彗"], "花": ["艹", "化"],
    "草原": [], "乐": ["乐"], "家": ["宀", "豕"], "国": ["玉", "口"], "人": ["人"],
    "大": ["大"], "中": ["中", "口"], "华": ["化", "十"], "龙": ["龙"], "虎": ["虎"],
    "飞": ["飞"], "翔": ["羊", "羽"], "明": ["日", "月"], "亮": ["高", "几"],
    "光": ["光", "小"], "辉": ["光", "军"], "金": ["金", "王"], "银": ["钅", "艮"],
    "玉": ["玉", "王"], "石": ["石", "口"], "林": ["木"], "森": ["木"],
    "海": ["氵", "每"], "河": ["氵", "可"], "湖": ["氵", "胡"], "江": ["氵", "工"],
    "春": ["三", "日"], "夏": ["夏"], "秋": ["禾", "火"], "冬": ["夂"],
    "东": ["东", "小"], "西": ["西"], "南": ["南"], "北": ["北"],
    "红": ["纟", "工"], "绿": ["纟", "录"], "蓝": ["艹", "监"], "白": ["白", "日"],
    "黑": ["黑", "里"], "黄": ["黄", "由"], "紫": ["此", "糸"], "粉": ["米", "分"],
}
# 形近易混字组：OCR 读成同组字给部分分
CONFUSION_GROUPS = [
    "青清情晴睛请", "草早", "原愿源", "小少", "阳扬杨", "果国", "鲜先",
    "狂王", "炫玄", "日目田", "月用", "人入八", "大天太", "土士",
    "未末", "己已巳", "干千", "午牛", "白百", "王玉", "木本",
]


@dataclass
class Candidate:
    x: float
    y: float
    w: float
    h: float
    score: float
    source: str               # 来源层，如 ocr-v6/clahe、template-char
    status: str = "suspected"  # normal / suspected
    matched_text: str = ""
    detail: str = ""
    sources: list = field(default_factory=list)

    def box(self):
        return (self.x, self.y, self.x + self.w, self.y + self.h)


def iou(a: Candidate, b: Candidate) -> float:
    ax1, ay1, ax2, ay2 = a.box(); bx1, by1, bx2, by2 = b.box()
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0 else 0.0


# ---------- 增强 ----------
def enhance_variants(frame_bgr):
    """返回 {名字: BGR图}。白字灰底/白字白底靠反色+对比度拉伸+高通救。"""
    out = {"original": frame_bgr}
    out["inverted"] = 255 - frame_bgr
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
    out["clahe"] = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    lo, hi = np.percentile(gray, [1, 99])
    if hi > lo:
        stretch = np.clip((gray.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
    else:
        stretch = gray
    out["stretch"] = cv2.cvtColor(stretch, cv2.COLOR_GRAY2BGR)
    blur = cv2.GaussianBlur(gray, (0, 0), 3)
    hp = cv2.addWeighted(gray, 2.0, blur, -1.0, 128)
    out["highpass"] = cv2.cvtColor(hp, cv2.COLOR_GRAY2BGR)
    return out


# ---------- 文字比对 ----------
def text_match_hypotheses(ocr_text, target):
    """OCR 文本与目标比对，返回 [(目标起始字下标, 匹配字数, 匹配分0-1, 说明)]。
    整串/子串/单字/偏旁/形近都算，多假设全保留。"""
    ocr_text = "".join(ocr_text.split())
    if not ocr_text or not target:
        return []
    n = len(target)
    hyps = []
    if ocr_text == target:
        return [(0, n, 1.0, "整串相等")]
    # 目标是 OCR 文本子串（框里带了别的字）
    pos = ocr_text.find(target)
    if pos >= 0:
        hyps.append((-pos, n, 0.95, "目标为OCR子串"))
        return hyps
    # OCR 文本是目标子串（只读出其中几个字）
    pos = target.find(ocr_text)
    if pos >= 0 and len(ocr_text) >= 1:
        # 重复字多义：所有出现位置都给假设
        starts = [i for i in range(n - len(ocr_text) + 1)
                  if target[i:i + len(ocr_text)] == ocr_text]
        score = 0.55 + 0.45 * len(ocr_text) / n
        for s in starts:
            hyps.append((s, len(ocr_text), score / (1 if len(starts) == 1 else 1.25),
                         f"读出{len(ocr_text)}字"))
        return hyps
    # 逐字比对：同位置或任意位置的相同字
    matched = []
    for i, ch in enumerate(target):
        if ch in ocr_text:
            matched.append(i)
    if matched:
        # 以第一个匹配字为锚，假设 OCR 框覆盖从该字起的连续段
        s = matched[0]
        m = max(1, min(len(ocr_text), n - s))
        hyps.append((s, m, 0.4 + 0.4 * len(matched) / n, f"部分字相同{len(matched)}/{n}"))
        return hyps
    # 偏旁：OCR 读出的字是某个目标字的部件
    for i, ch in enumerate(target):
        for comp in COMPONENTS.get(ch, []):
            if comp and comp in ocr_text:
                hyps.append((i, 1, 0.45, f"偏旁{comp}→{ch}"))
    if hyps:
        return hyps
    # 形近混淆
    for i, ch in enumerate(target):
        for g in CONFUSION_GROUPS:
            if ch in g and any(c in ocr_text for c in g if c != ch):
                hyps.append((i, 1, 0.35, "形近字"))
                return hyps
    return []



def load_rec_engine(models_dir):
    """首帧读字专用：只加载识别模型，不加载检测模型，冷启动快一个量级。"""
    rec = os.path.join(models_dir, "PP-OCRv6_rec_medium.onnx")
    if not os.path.exists(rec):
        raise RuntimeError(f"识别模型缺失: {rec}")
    from rapidocr import RapidOCR
    return RapidOCR(params={
        "Rec.model_path": rec,
        "Global.use_det": False, "Global.use_cls": False, "Global.use_rec": True,
        "Global.log_level": "warning",
    })


def ocr_crop_text(eng, frame_bgr, box):
    """框内小图读字：一遍原图，低分才 CLAHE 第二遍。"""
    x, y, w, h = [int(v) for v in box]
    pad = max(4, h // 4)
    crop = frame_bgr[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
    if crop.size == 0:
        return "", 0.0
    scale = max(1, min(2, 96 // max(1, h)))
    big = cv2.resize(crop, None, fx=scale, fy=scale,
                     interpolation=cv2.INTER_CUBIC) if scale > 1 else crop
    best = ("", 0.0)
    for img in (big, enhance_variants(big)["clahe"]):
        r = eng(img, use_det=False, use_cls=False, use_rec=True)
        if r is not None and r.txts:
            for txt, conf in zip(r.txts, r.scores):
                txt = "".join(txt.split())
                if conf > best[1]:
                    best = (txt, float(conf))
        if best[1] >= 0.85:
            break
    return best


def read_first_frame(path):
    if path.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")):
        img = cv2.imread(path)
        if img is None:
            raise RuntimeError(f"打不开图片: {path}")
        return img
    cap = cv2.VideoCapture(path)
    try:
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        raise RuntimeError(f"读不到视频首帧: {path}")
    return frame


def serve(models_dir):
    """常驻预热服务：启动加载+热身后打印 READY，stdin 每行一个 JSON 请求。"""
    eng = load_rec_engine(models_dir)
    dummy = np.full((48, 192, 3), 255, np.uint8)
    cv2.putText(dummy, "test", (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    try:
        eng(dummy, use_det=False, use_cls=False, use_rec=True)
    except Exception:
        pass
    print("READY", flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            frame = read_first_frame(req["input"])
            txt, conf = ocr_crop_text(eng, frame, req["box"])
            print(json.dumps({"first_frame_text": txt, "score": conf},
                             ensure_ascii=False), flush=True)
        except Exception as e:
            print(json.dumps({"error": f"{type(e).__name__}: {e}"},
                             ensure_ascii=False), flush=True)
    return 0


class Recognizer:
    def __init__(self, target_text, first_box, first_frame_bgr,
                 models=None, use_v5=True, ocr_variants=("original", "clahe", "inverted"),
                 det_limit=640, template_scales=(0.85, 1.0, 1.18), log=print,
                 technique="hybrid", ocr_passes=3, spot_check_every=30):
        assert technique in ("hybrid", "template", "ocr"), technique
        assert ocr_passes in (0, 1, 3, 5), ocr_passes
        self.technique = technique
        self.ocr_passes = ocr_passes
        self.spot_check_every = max(0, int(spot_check_every))
        self.use_v5 = use_v5
        self.det_limit = det_limit
        self._models = {**DEFAULT_MODELS, **(models or {})}
        self.prev_box = None
        self.velocity = (0.0, 0.0)
        self.frame_index = -1
        self.path_counts = {"fast": 0, "slow": 0, "ocr": 0, "spot": 0}
        self.last_path = ""
        self.last_ms = 0.0
        self.target = target_text
        self.n = max(1, len(target_text))
        self.fx, self.fy, self.fw, self.fh = [float(v) for v in first_box]
        self.cell_w = self.fw / self.n
        self.cell_h = self.fh
        self.ocr_variants = ocr_variants
        self.template_scales = template_scales
        self.log = log
        self.engines = {}
        self.templates = self._build_templates(first_frame_bgr)
        if technique != "template":
            self._load_engine("ocr-v6")

    def _load_engine(self, name):
        if name in self.engines:
            return self.engines[name]
        if name == "ocr-v5" and not self.use_v5:
            return None
        det_key, rec_key = ("v6_det", "v6_rec") if name == "ocr-v6" else ("v5_det", "v5_rec")
        det, rec = self._models.get(det_key), self._models.get(rec_key)
        if not (det and rec and os.path.exists(det) and os.path.exists(rec)):
            self.log(f"[模型] {name} 模型文件缺失，跳过该层: {det}, {rec}")
            return None
        from rapidocr import RapidOCR
        self.engines[name] = RapidOCR(params={
            "Det.model_path": det, "Rec.model_path": rec,
            "Global.use_cls": False, "Global.text_score": 0.05,
            "Global.log_level": "warning",
            "Det.limit_side_len": self.det_limit, "Det.box_thresh": 0.3,
            "Det.thresh": 0.2, "Det.unclip_ratio": 1.8,
        })
        self.log(f"[模型] {name}: {os.path.basename(det)} + {os.path.basename(rec)}")
        return self.engines[name]

    def _ocr_plan(self, passes=None):
        passes = self.ocr_passes if passes is None else passes
        if passes == 0:
            return []
        plan = [("ocr-v6", "original")]
        if passes >= 3:
            plan += [("ocr-v6", "clahe"), ("ocr-v6", "inverted")]
        if passes >= 5:
            plan += [("ocr-v5", "original"), ("ocr-v5", "clahe")]
        return plan

    # ---------- 首帧模板 ----------
    def _build_templates(self, first_frame_bgr):
        """整串/整字/子块模板（灰度+高通）。子块带其在整串中的偏移。"""
        gray = cv2.cvtColor(first_frame_bgr, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (0, 0), 3)
        hp = cv2.addWeighted(gray, 2.0, blur, -1.0, 128)
        x, y, w, h = int(self.fx), int(self.fy), int(self.fw), int(self.fh)
        templates = []
        for kind, img in [("gray", gray), ("highpass", hp)]:
            crop = img[y:y + h, x:x + w]
            if crop.size == 0:
                continue
            templates.append(dict(kind=kind, name="whole", img=crop,
                                  off_x=0.0, off_y=0.0, char_idx=-1, thresh=0.55))
            cw = w / self.n
            for i in range(self.n):
                cx = int(round(i * cw)); cw_i = int(round((i + 1) * cw)) - cx
                cell = crop[:, cx:cx + cw_i]
                if cell.size == 0:
                    continue
                templates.append(dict(kind=kind, name="char", img=cell,
                                      off_x=cx, off_y=0.0, char_idx=i, thresh=0.60))
                # 偏旁子块：左/右/上/下半 + 四象限
                hh, ww = cell.shape
                subs = [("left", 0, 0, ww // 2, hh), ("right", ww // 2, 0, ww - ww // 2, hh),
                        ("top", 0, 0, ww, hh // 2), ("bottom", 0, hh // 2, ww, hh - hh // 2),
                        ("tl", 0, 0, ww // 2, hh // 2), ("tr", ww // 2, 0, ww - ww // 2, hh // 2),
                        ("bl", 0, hh // 2, ww // 2, hh - hh // 2),
                        ("br", ww // 2, hh // 2, ww - ww // 2, hh - hh // 2)]
                for sname, sx, sy, sw, sh in subs:
                    if sw < 6 or sh < 6:
                        continue
                    templates.append(dict(kind=kind, name=f"sub-{sname}",
                                          img=cell[sy:sy + sh, sx:sx + sw],
                                          off_x=cx + sx, off_y=sy, char_idx=i, thresh=0.65))
        return templates

    # ---------- OCR 层 ----------
    def _ocr_candidates(self, variants, passes=None):
        cands = []
        # OCR 输入限尺寸：长边压到 960，坐标按比例还原，检测模型内部再限 640
        sample = variants["original"]
        ds = min(1.0, 960.0 / max(sample.shape[:2]))
        if ds < 1.0:
            variants = {k: cv2.resize(v, None, fx=ds, fy=ds,
                                      interpolation=cv2.INTER_AREA)
                        for k, v in variants.items()}
        inv = 1.0 / ds
        t_start = time.time()
        for pi, (eng_name, var) in enumerate(self._ocr_plan(passes)):
            # 每帧0.3秒封顶：后续遍数只在预算内跑，第一遍结果已保留
            if pi > 0 and time.time() - t_start > 0.16:
                break
            eng = self._load_engine(eng_name)
            if eng is None:
                continue
            if True:
                img = variants[var]
                try:
                    r = eng(img)
                except Exception as e:  # 单层失败不拖垮整帧
                    self.log(f"[警告] {eng_name}/{var} 失败: {e}")
                    continue
                if r is None or r.boxes is None or r.txts is None:
                    continue
                for box, txt, conf in zip(r.boxes, r.txts, r.scores):
                    xs = [p[0] for p in box]; ys = [p[1] for p in box]
                    bx, by = min(xs) * inv, min(ys) * inv
                    bw, bh = (max(xs) - min(xs)) * inv, (max(ys) - min(ys)) * inv
                    if bw < 4 or bh < 4:
                        continue
                    hyps = text_match_hypotheses(txt, self.target)
                    size_ok = 0.45 <= bh / self.cell_h <= 2.2
                    if not hyps:
                        # 文字对不上但尺寸像水印：疑似误报候选保留（宁可错杀）
                        if size_ok and 0.5 <= bw / self.fw <= 2.0:
                            cands.append(Candidate(bx, by, bw, bh, 0.25,
                                                   f"{eng_name}/{var}", "suspected",
                                                   txt, "文字不符但尺寸相近"))
                        continue
                    for start_idx, m, mscore, why in hyps:
                        # 由匹配段反推整串框：字格宽以首帧为准并与 OCR 框宽融合
                        ocr_cell = bw / max(1, m + max(0, -start_idx))
                        scale = ocr_cell / self.cell_w if self.cell_w else 1.0
                        scale = min(max(scale, 0.5), 2.0)
                        cell_w = self.cell_w * scale
                        cell_h = self.cell_h * scale
                        # OCR 框高通常略大于字格高，取两者中更接近首帧比例者
                        full_w = cell_w * self.n
                        full_x = bx - max(0, start_idx) * cell_w + min(0, start_idx) * cell_w
                        full_y = by + (bh - cell_h) / 2
                        size_score = 1.0 - min(0.5, abs(np.log(max(scale, 1e-6))) * 0.5)
                        score = float(conf) * 0.5 + mscore * 0.4 + size_score * 0.1
                        status = "normal" if score >= 0.6 else "suspected"
                        cands.append(Candidate(full_x, full_y, full_w, cell_h,
                                               round(score, 4), f"{eng_name}/{var}",
                                               status, txt, why))
        return cands

    # ---------- 模板层 ----------
    def _template_candidates(self, frame_bgr, names=None, kinds=None, scales=None, region=None):
        # 全图搜索降采样：宽>900 压到一半，匹配面积变 1/4，坐标还原
        ox = oy = 0
        if region is not None:
            H, W = frame_bgr.shape[:2]
            rx1 = max(0, int(region[0])); ry1 = max(0, int(region[1]))
            rx2 = min(W, int(region[0] + region[2])); ry2 = min(H, int(region[1] + region[3]))
            frame_bgr = frame_bgr[ry1:ry2, rx1:rx2]
            ox, oy = rx1, ry1
        ds = 0.5 if frame_bgr.shape[1] > 900 else 1.0
        small = cv2.resize(frame_bgr, None, fx=ds, fy=ds,
                           interpolation=cv2.INTER_AREA) if ds < 1.0 else frame_bgr
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (0, 0), 3)
        hp = cv2.addWeighted(gray, 2.0, blur, -1.0, 128)
        imgs = {"gray": gray, "highpass": hp}
        cands = []
        for t in self.templates:
            if names is not None and not any(t["name"] == n or t["name"].startswith(n) for n in names):
                continue
            if kinds is not None and t["kind"] not in kinds:
                continue
            img = imgs[t["kind"]]
            for scale in (scales if scales is not None else self.template_scales):
                tw = max(4, int(round(t["img"].shape[1] * scale * ds)))
                th = max(4, int(round(t["img"].shape[0] * scale * ds)))
                if tw >= img.shape[1] or th >= img.shape[0]:
                    continue
                cache_key = (tw, th)
                tpl = t.setdefault("_cache", {}).get(cache_key)
                if tpl is None:
                    tpl = cv2.resize(t["img"], (tw, th),
                                     interpolation=cv2.INTER_AREA)
                    t["_cache"][cache_key] = tpl
                if tpl.std() < 3:  # 模板本身没纹理，匹配无意义
                    continue
                res = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED)
                # 取峰值（NMS 半径=模板宽一半），每模板每尺度最多 3 个
                work = res.copy()
                for _ in range(3):
                    _, peak, _, loc = cv2.minMaxLoc(work)
                    if peak < t["thresh"]:
                        break
                    px, py = loc[0] / ds, loc[1] / ds
                    full_x = ox + px - t["off_x"] * scale
                    full_y = oy + py - t["off_y"] * scale
                    score = float(peak)
                    if t["name"].startswith("sub"):
                        score *= 0.92  # 子块证据弱于整字
                    cands.append(Candidate(
                        full_x, full_y, self.fw * scale, self.fh * scale,
                        round(score, 4), f"template-{t['name']}/{t['kind']}",
                        "normal" if score >= 0.75 else "suspected",
                        self.target[t["char_idx"]] if t["char_idx"] >= 0 else self.target,
                        f"corr={peak:.3f} scale={scale}"))
                    r = max(4, tw // 2)
                    cv2.rectangle(work, (loc[0] - r, loc[1] - r),
                                  (loc[0] + r, loc[1] + r), -1, -1)
        # 子块单独命中噪声大：要求至少两个子块对同一整串框位置达成一致，
        # 或单个子块分数很高，才保留（真偏旁会有上/左上/右上多块互证）
        subs = [c for c in cands if c.source.startswith("template-sub")]
        others = [c for c in cands if not c.source.startswith("template-sub")]
        kept_subs = []
        for c in subs:
            agree = sum(1 for o in subs if o is not c
                        and abs(o.x - c.x) < 0.25 * c.w
                        and abs(o.y - c.y) < 0.5 * c.h
                        and abs(o.w - c.w) < 0.3 * c.w)
            if agree >= 1 or c.score >= 0.82:
                kept_subs.append(c)
        return others + kept_subs

    # ---------- 合并 ----------
    @staticmethod
    def merge(cands, max_candidates=20):
        """同位置合并（IoU>0.45 或中心距<0.4*框宽），不同位置全保留。"""
        cands = sorted(cands, key=lambda c: -c.score)
        kept = []
        for c in cands:
            hit = None
            for k in kept:
                cx = abs((c.x + c.w / 2) - (k.x + k.w / 2))
                cy = abs((c.y + c.h / 2) - (k.y + k.h / 2))
                if iou(c, k) > 0.45 or (cx < 0.4 * k.w and cy < 0.6 * k.h):
                    hit = k
                    break
            if hit is None:
                c.sources = [c.source]
                kept.append(c)
            else:
                if c.source not in hit.sources:
                    hit.sources.append(c.source)
                # 多层互证加分（封顶）
                hit.score = round(min(0.95, hit.score + 0.01), 4)
                if hit.score >= 0.65:
                    hit.status = "normal"
        kept.sort(key=lambda c: -(c.score + 0.02 * len(c.sources)))
        return kept[:max_candidates]

    def _gray_hp(self, frame_bgr):
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (0, 0), 3)
        hp = cv2.addWeighted(gray, 2.0, blur, -1.0, 128)
        return gray, hp

    def _fast_path(self, frame_bgr):
        """ROI整串模板匹配。返回Candidate或None。prev为空时用首帧框作起点。"""
        base = self.prev_box or (self.fx, self.fy, self.fw, self.fh)
        bx, by, bw, bh = base
        vx, vy = self.velocity
        mx = max(70.0, bw * 0.7 + abs(vx) * 2)
        my = max(50.0, bh * 1.2 + abs(vy) * 2)
        H, W = frame_bgr.shape[:2]
        x1 = max(0, int(bx + vx - mx)); y1 = max(0, int(by + vy - my))
        x2 = min(W, int(bx + vx + bw + mx)); y2 = min(H, int(by + vy + bh + my))
        roi_bgr = frame_bgr[y1:y2, x1:x2]
        gray, hp = self._gray_hp(roi_bgr)
        best = None
        peaks = {}
        for kind, img in (("highpass", hp), ("gray", gray)):
            tpl = next((t["img"] for t in self.templates
                        if t["name"] == "whole" and t["kind"] == kind), None)
            if tpl is None or tpl.std() < 3:
                continue
            roi = img
            if roi.shape[0] < tpl.shape[0] or roi.shape[1] < tpl.shape[1]:
                continue
            res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
            _, peak, _, loc = cv2.minMaxLoc(res)
            peaks[kind] = float(peak)
            if best is None or peak > best[0]:
                best = (float(peak), x1 + loc[0], y1 + loc[1], kind)
        if best is None:
            return None
        peak, px, py, kind = best
        # 高通单独高分可能是背景纹理误锁（跳变后旧位置），须灰度互证
        if peaks.get("gray", 0) < 0.45 and peak < 0.88:
            return None
        if peak < 0.45:
            return None
        return Candidate(float(px), float(py), self.fw, self.fh, round(peak, 4),
                         f"template-fast/{kind}",
                         "normal" if peak >= 0.60 else "suspected",
                         self.target, f"roi corr={peak:.3f}")

    def _slow_path(self, frame_bgr, with_ocr=True):
        """全图整串→逐字→偏旁→OCR逐级，任一级高分即停（候选全保留合并）。"""
        roi_cands = []
        roi_near = None
        if self.prev_box:
            px, py, pw, ph = self.prev_box
            vx, vy = self.velocity
            region = (px + vx - pw * 0.8, py + vy - ph * 1.5,
                      pw * 2.6, ph * 4.0)
            roi_cands = self._template_candidates(
                frame_bgr, names=("whole", "char", "sub-"),
                kinds=("gray",), scales=(1.0,), region=region)
            for c in roi_cands:
                if (c.score >= 0.88 and abs(c.x - (px + vx)) < 0.35 * pw
                        and abs(c.y - (py + vy)) < 0.6 * ph):
                    roi_near = c
                    break
        cands = self._template_candidates(frame_bgr, names=("whole", "char"),
                                          kinds=("gray",), scales=(1.0,))
        kept = self.merge(cands + roi_cands)
        if kept and kept[0].score >= 0.85 and kept[0].source.startswith(
                ("template-whole", "template-char")):
            return kept
        if roi_near is not None:
            return self.merge(roi_cands)
        cands = cands + roi_cands
        kept = self.merge(cands)
        if not kept or kept[0].score < 0.62:
            cands += self._template_candidates(frame_bgr, names=("whole", "char"),
                                               kinds=("highpass",), scales=(1.0,))
            kept = self.merge(cands)
        if not kept or kept[0].score < 0.75:
            cands += self._template_candidates(frame_bgr, names=("sub-",),
                                               kinds=("gray",), scales=(1.0,))
            kept = self.merge(cands)
        if not kept or kept[0].score < 0.62:
            cands += self._template_candidates(frame_bgr, names=("sub-",),
                                               kinds=("highpass",), scales=(1.0,))
            kept = self.merge(cands)
        if (not kept or kept[0].score < 0.55) and self.template_scales != (1.0,):
            cands += self._template_candidates(
                frame_bgr, scales=tuple(x for x in self.template_scales if x != 1.0))
            kept = self.merge(cands)
        if with_ocr and self.technique != "template" and (not kept or kept[0].score < 0.62):
            variants = enhance_variants(frame_bgr)
            cands += self._ocr_candidates(variants)
            kept = self.merge(cands)
        return kept

    def _finish(self, kept):
        strong = [c for c in kept if c.score >= 0.85
                  and any(src.startswith("ocr-") for src in c.sources)]
        if strong:
            anchor = max(strong, key=lambda c: c.score)
            kept = [c for c in kept
                    if c is anchor or iou(c, anchor) > 0.2 or c.score >= 0.88]
        if any(c.status == "normal" for c in kept):
            status = "normal"
        elif kept:
            status = "suspected"
        else:
            status = "unrecognized"
        if kept:
            top = kept[0]
            if self.prev_box:
                self.velocity = (top.x - self.prev_box[0], top.y - self.prev_box[1])
            self.prev_box = (top.x, top.y, top.w, top.h)
        return status, kept

    def recognize_frame(self, frame_bgr):
        t0 = time.time()
        self.frame_index += 1
        if self.technique == "ocr":
            self.path_counts["ocr"] += 1
            self.last_path = "ocr"
            variants = enhance_variants(frame_bgr)
            kept = self.merge(self._ocr_candidates(variants))
            status, kept = self._finish(kept)
        else:
            fast = self._fast_path(frame_bgr)
            spot = (self.technique == "hybrid" and self.spot_check_every
                    and self.frame_index > 0
                    and self.frame_index % self.spot_check_every == 0)
            if fast is not None and fast.score >= 0.85 and not spot:
                self.path_counts["fast"] += 1
                self.last_path = "fast"
                fast.sources = [fast.source]
                status, kept = self._finish([fast])
            elif spot and fast is not None and fast.score >= 0.85:
                # OCR抽查纠偏：1遍全图核对，对不上以OCR为准并保留多候选
                self.path_counts["spot"] += 1
                self.last_path = "spot"
                variants = enhance_variants(frame_bgr)
                ocr = self._ocr_candidates(variants, passes=1)
                fast.sources = [fast.source]
                status, kept = self._finish(self.merge([fast] + ocr))
            else:
                self.path_counts["slow"] += 1
                self.last_path = "slow"
                kept = self._slow_path(frame_bgr)
                if self.prev_box:
                    px, py, pw, ph = self.prev_box
                    pred = Candidate(px + self.velocity[0], py + self.velocity[1],
                                     pw, ph, 0.40, "prev-predicted", "suspected",
                                     self.target, "上一帧位置预测候选")
                    pred.sources = [pred.source]
                    kept = self.merge(kept + [pred])
                if fast is not None:
                    fast.sources = [fast.source]
                    kept = self.merge([fast] + kept)
                status, kept = self._finish(kept)
        self.last_ms = (time.time() - t0) * 1000
        return status, kept

    def first_frame_ocr(self, frame_bgr):
        if "rec-only" not in self.engines:
            self.engines["rec-only"] = load_rec_engine(
                os.path.dirname(self._models["v6_rec"]))
        return ocr_crop_text(self.engines["rec-only"], frame_bgr,
                             (self.fx, self.fy, self.fw, self.fh))


def iter_frames(input_path, max_frames=0, stride=1):
    """视频文件 / 图片目录 / 单图 -> (帧号, BGR帧, fps)。"""
    if os.path.isdir(input_path):
        files = sorted(f for f in os.listdir(input_path)
                       if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")))
        for i, f in enumerate(files):
            if max_frames and i >= max_frames:
                break
            if i % stride:
                continue
            img = cv2.imread(os.path.join(input_path, f))
            if img is not None:
                yield i, img, 0.0
        return
    if input_path.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")):
        img = cv2.imread(input_path)
        if img is not None:
            yield 0, img, 0.0
        return
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise SystemExit(f"打不开输入: {input_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if max_frames and i >= max_frames:
            break
        if i % stride == 0:
            yield i, frame, fps
        i += 1
    cap.release()


def main(argv=None):
    ap = argparse.ArgumentParser(description="v2 水印识别原型")
    ap.add_argument("--input", required=True, help="视频 / 图片目录 / 图片")
    ap.add_argument("--text", default="", help="目标水印文字")
    ap.add_argument("--box", required=True, help="首帧框 x,y,w,h")
    ap.add_argument("--first-frame", default="", help="首帧图片（默认取输入第一帧）")
    ap.add_argument("--out", default="", help="输出 JSON 路径")
    ap.add_argument("--models-dir", default=os.path.join(HERE, "models"))
    ap.add_argument("--no-v5", action="store_true", help="不用 PP-OCRv5_server 复核层")
    ap.add_argument("--ocr-variants", default="original,clahe,inverted")
    ap.add_argument("--det-limit", type=int, default=640)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--first-frame-ocr", action="store_true", help="只识别首帧框内文字")
    ap.add_argument("--technique", choices=("hybrid", "template", "ocr"),
                    default="hybrid", help="识别技术（默认混合）")
    ap.add_argument("--ocr-passes", type=int, choices=(0, 1, 3, 5), default=3,
                    help="OCR遍数：1=v6原图 3=v6三增强 5=加v5两遍")
    ap.add_argument("--serve", action="store_true", help="常驻预热服务（首帧读字）")
    ap.add_argument("--spot-check-every", type=int, default=30,
                    help="混合模式OCR抽查间隔帧数，0=不抽查")
    args = ap.parse_args(argv)
    if args.serve:
        return serve(args.models_dir)

    box = [float(v) for v in args.box.split(",")]
    assert len(box) == 4, "--box 格式 x,y,w,h"
    models = {
        "v6_det": os.path.join(args.models_dir, "PP-OCRv6_det_medium.onnx"),
        "v6_rec": os.path.join(args.models_dir, "PP-OCRv6_rec_medium.onnx"),
        "v5_det": os.path.join(args.models_dir, "ch_PP-OCRv5_det_server.onnx"),
        "v5_rec": os.path.join(args.models_dir, "ch_PP-OCRv5_rec_server.onnx"),
    }
    frames = list(iter_frames(args.input, max_frames=1))
    if not frames:
        raise SystemExit("输入里没有可读的帧")
    first = cv2.imread(args.first_frame) if args.first_frame else frames[0][1]

    if args.first_frame_ocr:
        eng = load_rec_engine(args.models_dir)
        txt, conf = ocr_crop_text(eng, first, box)
        payload = {"first_frame_text": txt, "score": conf}
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
        print(json.dumps(payload, ensure_ascii=False))
        return 0
    rec = Recognizer(args.text or "?", box, first, models=models,
                     use_v5=not args.no_v5,
                     ocr_variants=tuple(args.ocr_variants.split(",")),
                     det_limit=args.det_limit,
                     technique=args.technique, ocr_passes=args.ocr_passes,
                     spot_check_every=args.spot_check_every)
    if not args.text:
        raise SystemExit("需要 --text 目标水印文字（或先用 --first-frame-ocr 识别）")

    results = []
    t0 = time.time()
    for idx, frame, fps in iter_frames(args.input, args.max_frames, args.stride):
        status, cands = rec.recognize_frame(frame)
        results.append({
            "frame": idx,
            "path": rec.last_path,
            "elapsed_ms": round(rec.last_ms, 1),
            "time_sec": round(idx / fps, 3) if fps else None,
            "status": status,
            "candidates": [{**asdict(c),
                            "x": round(float(c.x), 1), "y": round(float(c.y), 1),
                            "w": round(float(c.w), 1), "h": round(float(c.h), 1),
                            "score": round(float(c.score), 4)}
                           for c in cands],
        })
        print(f"帧 {idx}: {status} 候选 {len(cands)} "
              f"最高分 {cands[0].score if cands else 0}", flush=True)
        if args.out and len(results) % 10 == 0:
            _write_results(args, box, results, rec, t0)
    summary = _summary(results, rec, t0, args)
    out = {"target_text": args.text, "first_box": box, "summary": summary,
           "frames": results}
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
        print(f"已写 {args.out}")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


def _summary(results, rec, t0, args):
    return {
        "total": len(results),
        "normal": sum(r["status"] == "normal" for r in results),
        "suspected": sum(r["status"] == "suspected" for r in results),
        "unrecognized": sum(r["status"] == "unrecognized" for r in results),
        "elapsed_sec": round(time.time() - t0, 1),
        "avg_ms_per_frame": round(sum(r["elapsed_ms"] for r in results) / max(1, len(results)), 1),
        "max_ms_per_frame": round(max((r["elapsed_ms"] for r in results), default=0), 1),
        "technique": args.technique,
        "ocr_passes": args.ocr_passes,
        "path_counts": rec.path_counts,
    }


def _write_results(args, box, results, rec, t0):
    out = {"target_text": args.text, "first_box": box,
           "summary": _summary(results, rec, t0, args), "frames": results}
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    os.replace(tmp, args.out)


if __name__ == "__main__":
    sys.exit(main())
