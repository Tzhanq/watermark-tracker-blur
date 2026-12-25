#!/usr/bin/env python3
"""v2 水印识别：默认纯模板，混合第二、纯OCR第三（快路径ROI模板+慢路径逐级+OCR抽查纠偏）（快路径ROI模板+慢路径逐级+OCR抽查纠偏），宁可多框不可漏。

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
import threading
import time
from dataclasses import dataclass, field, asdict

# 与 Rust 父进程的管道协议固定 UTF-8：Windows 默认控制台编码(cp936/cp1252)
# 写出的中文行不是 UTF-8，父进程按 UTF-8 逐行读会报错断开读端，
# 子进程再 print 就 OSError [Errno 22] Invalid argument（Windows 破裂管道）。
# 这是内部管道协议编码，不是强制控制台/文件编码。
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import cv2
import numpy as np
cv2.setNumThreads(max(1, min(4, os.cpu_count() or 1)))

HERE = os.path.dirname(os.path.abspath(__file__))


def win_short_path(path):
    """Windows 下 OpenCV/ONNX Runtime 走 ANSI 路径 API，中文路径会打开失败
    (Invalid argument)。转 8.3 短路径(纯 ASCII)再交给它们；非 Windows 原样。"""
    if os.name != "nt" or not path or all(ord(c) < 128 for c in str(path)):
        return path
    try:
        import ctypes
        buf = ctypes.create_unicode_buffer(32768)
        n = ctypes.windll.kernel32.GetShortPathNameW(str(path), buf, len(buf))
        if n and n < len(buf):
            return buf.value
    except Exception:
        pass
    return path


def imread_unicode(path):
    """cv2.imread 在 Windows 打不开中文路径图片；读字节再解码，整类绕开。"""
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except Exception:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)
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
    l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(max(1, min(8, frame_bgr.shape[1] // 8)), max(1, min(8, frame_bgr.shape[0] // 8)))).apply(l)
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



def load_rec_engine(models_dir, small=False):
    """首帧读字专用：只加载识别模型，不加载检测模型，冷启动快一个量级。"""
    rec = win_short_path(os.path.join(models_dir, "PP-OCRv6_rec_small.onnx" if small else "PP-OCRv6_rec_medium.onnx"))
    if not os.path.exists(rec):
        raise RuntimeError(f"识别模型缺失: {rec}")
    from rapidocr import RapidOCR
    return RapidOCR(params={
        "Rec.model_path": rec,
        "Global.use_det": False, "Global.use_cls": False, "Global.use_rec": True,
        "Global.log_level": "warning",
    })


def _as_bgr(frame):
    """任意输入帧统一成 uint8 三通道 BGR；空图返回 None。"""
    if frame is None:
        return None
    img = np.asarray(frame)
    if img.size == 0 or img.ndim < 2:
        return None
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 1:
        return cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return np.ascontiguousarray(img[:, :, :3])


def ocr_crop_text(eng, frame_bgr, box, fast=False):
    """框内小图读字：一遍原图，低分才 CLAHE 第二遍。
    坐标钳制到画面内、负宽高纠正、贴边补边、小框放大到识别高度，
    任一增强失败不拖垮整次识别（整类 Bad argument 防护）。"""
    frame = _as_bgr(frame_bgr)
    if frame is None:
        return "", 0.0
    fh, fw = frame.shape[:2]
    x, y, w, h = [float(v) for v in box]
    if w < 0:
        x, w = x + w, -w
    if h < 0:
        y, h = y + h, -h
    pad = max(4.0, h / 4)
    x0 = int(max(0, np.floor(x - pad))); y0 = int(max(0, np.floor(y - pad)))
    x1 = int(min(fw, np.ceil(x + w + pad))); y1 = int(min(fh, np.ceil(y + h + pad)))
    if x1 <= x0 or y1 <= y0:
        return "", 0.0
    crop = frame[y0:y1, x0:x1]
    # 放大到高约64px（小字可读），宽上限1024防爆
    scale = (64.0 if fast else 96.0) / max(1, crop.shape[0])
    scale = float(min(max(scale, 1.0), 6.0, 1536.0 / max(1, crop.shape[1])))
    if scale > 1.01:
        crop = cv2.resize(crop, (max(1, round(crop.shape[1] * scale)),
                                 max(1, round(crop.shape[0] * scale))),
                          interpolation=cv2.INTER_CUBIC)
    # 补白边：识别模型对贴边文字不友好
    crop = cv2.copyMakeBorder(crop, 8, 8, 8, 8, cv2.BORDER_REPLICATE)
    crop = np.ascontiguousarray(crop)
    variants = [crop]
    if not fast:
        try:
            variants.append(enhance_variants(crop)["clahe"])
        except Exception:
            pass
    best = ("", 0.0)
    for img in variants:
        try:
            r = eng(np.ascontiguousarray(img), use_det=False, use_cls=False, use_rec=True)
        except Exception:
            continue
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
        img = imread_unicode(path)
        if img is None:
            raise RuntimeError(f"打不开图片: {path}")
        return img
    cap = cv2.VideoCapture(win_short_path(path))
    try:
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        raise RuntimeError(f"读不到视频首帧: {path}")
    return frame


def safe_print(*a, **kw):
    """父进程读端关闭时 print 在 Windows 抛 OSError Errno22，吞掉不崩。"""
    try:
        print(*a, **kw)
    except OSError:
        pass


def serve(models_dir):
    """常驻预热服务：启动加载+热身后打印 READY，stdin 每行一个 JSON 请求。"""
    t0 = time.time()
    print(f"[serve] 加载识别模型 models_dir={models_dir}", file=sys.stderr, flush=True)
    eng = load_rec_engine(models_dir)
    print(f"[serve] 模型加载 {time.time()-t0:.2f}s", file=sys.stderr, flush=True)
    dummy = np.full((48, 192, 3), 255, np.uint8)
    cv2.putText(dummy, "test", (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    try:
        eng(dummy, use_det=False, use_cls=False, use_rec=True)
    except Exception:
        pass
    print(f"[serve] 热身完成总耗时 {time.time()-t0:.2f}s", file=sys.stderr, flush=True)
    safe_print("READY", flush=True)
    try:
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            rt0 = time.time()
            frame = read_first_frame(req.get("crop") or req["input"])
            if req.get("crop"):
                # 已是框内小图，框坐标归零
                req["box"] = [0, 0, frame.shape[1], frame.shape[0]]
            print(f"[serve] 读首帧 {time.time()-rt0:.2f}s shape={frame.shape}", file=sys.stderr, flush=True)
            txt, conf = ocr_crop_text(eng, frame, req["box"])
            print(f"[serve] 请求#{req.get('id')} 耗时 {time.time()-rt0:.2f}s text={txt!r}", file=sys.stderr, flush=True)
            safe_print(json.dumps({"id": req.get("id"), "first_frame_text": txt, "score": conf},
                             ensure_ascii=False), flush=True)
        except Exception as e:
            import traceback; traceback.print_exc()
            safe_print(json.dumps({"id": req.get("id") if 'req' in dir() else None,
                                   "error": f"{type(e).__name__}: {e}"},
                             ensure_ascii=False), flush=True)
    return 0


class Recognizer:
    def __init__(self, target_text, first_box, first_frame_bgr,
                 models=None, use_v5=True, ocr_variants=("original", "clahe", "inverted"),
                 det_limit=960, template_scales=(0.75, 0.85, 1.0, 1.18, 1.35), log=safe_print,
                 technique="template", ocr_passes=0, spot_check_every=30, max_boxes=1):
        assert technique in ("hybrid", "template", "ocr"), technique
        assert ocr_passes in (0, 1, 2, 3, 4, 5), ocr_passes
        self.technique = technique
        self.ocr_passes = ocr_passes
        self.spot_check_every = max(0, int(spot_check_every))
        self.max_boxes = max(1, min(5, int(max_boxes)))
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
        # 小字糊成一坨：框高小/单字格小则整坨跟踪，不逐字识别、
        # 不要求字形/OCR读字，用户框选的整块移动到哪框到哪
        self.blob_mode = self.fh <= 30 or self.cell_w <= 18
        self.ocr_variants = ocr_variants
        self.template_scales = template_scales
        self.log = log
        self.engines = {}
        self._cache = {}
        self._reliable_box = None
        self._spot_thread = None
        self._force_slow = False
        self.last_candidates = []
        self.last_cut = False
        self._prev_small = None
        self._miss_streak = 0
        self._ocr_offset = None
        self._pos_hist = []
        self._glyph_kind = "strokepos"
        self.templates = self._build_templates(first_frame_bgr)
        self._stroke_offset = (0.0, 0.0)
        self._jump_hist = []
        self._last_jump_frame = -999
        self._cut_since_jump = False
        self._peak_counts = {}
        self._ocr_lock = threading.Lock()
        try:
            self._cache = {}
            region = (self.fx - self.fw, self.fy - self.fh * 2, self.fw * 3, self.fh * 5)
            cands = self._template_candidates(first_frame_bgr, names=("whole",),
                        kinds=("strokepos", "strokeneg"), scales=(1.0,),
                        region=region, max_peaks=3)
            near = [c for c in cands if abs(c.x - self.fx) < 0.5 * self.fw
                    and abs(c.y - self.fy) < 1.0 * self.fh]
            if near:
                b = max(near, key=lambda c: c.score)
                ox, oy = self.fx - b.x, self.fy - b.y
                if abs(ox) <= 0.25 * self.fw and abs(oy) <= 0.5 * self.fh:
                    self._stroke_offset = (ox, oy)
        except Exception:
            pass
        if technique != "template":
            # 预加载+热身在初始化完成，不计入任何一帧（抽查首帧不再几十秒）
            eng = self._load_engine("ocr-v6")
            try:
                self.engines["rec-only"] = load_rec_engine(
                    os.path.dirname(self._models["v6_rec"]))
                ocr_crop_text(self.engines["rec-only"],
                              np.full((64, 256, 3), 255, np.uint8), (10, 10, 200, 40))
            except Exception:
                pass
            try:
                self.engines["rec-small"] = load_rec_engine(
                    os.path.dirname(self._models["v6_rec"]), small=True)
                ocr_crop_text(self.engines["rec-small"],
                              np.full((64, 256, 3), 255, np.uint8), (10, 10, 200, 40), fast=True)
            except Exception:
                pass
            try:
                feng = self._load_engine("ocr-v6-smallfull")
                if feng is not None:
                    feng(first_frame_bgr)
            except Exception:
                pass
            try:
                reng = self._load_engine("ocr-v6-region")
                if reng is not None:
                    for _ in range(3):
                        reng(np.full((192, 256, 3), 255, np.uint8))
            except Exception:
                pass
            if ocr_passes >= 4:
                eng5 = self._load_engine("ocr-v5")
                if eng5 is not None:
                    try:
                        eng5(np.full((360, 640, 3), 255, np.uint8))
                    except Exception:
                        pass

    def _load_engine(self, name):
        if name in self.engines:
            return self.engines[name]
        if name == "ocr-v5" and not self.use_v5:
            return None
        det_key, rec_key = ("v6_det", "v6_rec") if name.startswith("ocr-v6") else ("v5_det", "v5_rec")
        det, rec = (win_short_path(self._models.get(det_key)),
                    win_short_path(self._models.get(rec_key)))
        if name.endswith("-region") or name.endswith("-smallfull"):
            # 区域OCR用small模型：medium每帧>0.3s，small区域检测约1/5耗时
            d = os.path.dirname(self._models.get(det_key) or "")
            sd = os.path.join(d, "PP-OCRv6_det_small.onnx")
            sr = os.path.join(d, "PP-OCRv6_rec_small.onnx")
            if os.path.exists(sd) and os.path.exists(sr):
                det, rec = win_short_path(sd), win_short_path(sr)
        if not (det and rec and os.path.exists(det) and os.path.exists(rec)):
            self.log(f"[模型] {name} 模型文件缺失，跳过该层: {det}, {rec}")
            return None
        from rapidocr import RapidOCR
        self.engines[name] = RapidOCR(params={
            "EngineConfig.onnxruntime.intra_op_num_threads": 2,
            "Det.model_path": det, "Rec.model_path": rec,
            "Global.use_cls": False, "Global.text_score": 0.05,
            "Global.log_level": "warning",
            "Det.limit_side_len": 256 if name.endswith("-region") else 576 if name.endswith("-smallfull") else self.det_limit,
            "Det.limit_type": "min" if name.endswith("-region") else "max",
            "Det.box_thresh": 0.3,
            "Det.thresh": 0.2, "Det.unclip_ratio": 1.8,
        })
        self.log(f"[模型] {name}: {os.path.basename(det)} + {os.path.basename(rec)}")
        return self.engines[name]

    def _ocr_plan(self, passes=None):
        passes = self.ocr_passes if passes is None else passes
        if passes == 0:
            return []
        plan = [("ocr-v6", "original"), ("ocr-v6", "clahe"),
                ("ocr-v6", "inverted"), ("ocr-v5", "original"),
                ("ocr-v5", "clahe")]
        return plan[:passes]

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
        # 镜像/翻转模板：画面翻转、字镜像也能匹配（只灰度，控速度）。
        # 镜像后模板在整串中的偏移左右互换，推算整串位置公式不变。
        flipped = []
        for t in templates:
            if t["kind"] != "gray":
                continue
            tw = t["img"].shape[1]
            flipped.append(dict(kind="gray", name=t["name"], img=cv2.flip(t["img"], 1),
                                off_x=w - t["off_x"] - tw, off_y=t["off_y"],
                                char_idx=t["char_idx"], thresh=t["thresh"], flip=True))
            flipped.append(dict(kind="gray", name=t["name"], img=cv2.flip(t["img"], 0),
                                off_x=t["off_x"], off_y=h - t["off_y"] - t["img"].shape[0],
                                char_idx=t["char_idx"], thresh=t["thresh"], flip=True))
        # 整坨笔画能量，不逐字；亮字/暗字双极性都备
        for kind, src in (("blob", cv2.subtract(gray, blur)),
                          ("blobneg", cv2.subtract(blur, gray))):
            blob_crop = cv2.GaussianBlur(src[y:y + h, x:x + w], (0, 0), 1.5)
            if blob_crop.size:
                templates.append(dict(kind=kind, name="whole", img=blob_crop,
                                      off_x=0.0, off_y=0.0, char_idx=-1, thresh=0.40))
        # 整坨模板与字形模板并存：糊成一坨时整坨兜底，字形仍互证
        return templates + flipped + self._glyph_templates(w, h, first_frame_bgr)

    def _glyph_templates(self, w, h, first_frame_bgr=None):
        """通用字形笔画模板：按用户输入文字渲染，保宽高比（旧版拉伸到框
        尺寸把笔画压变形，真位置反而不是峰）。多宽度档覆盖用户框选松紧
        差异；整串/单字/半字同源切片，半字可推整串。极性由首帧框内
        正/负高通与字形的相关决定（白字正、黑字负），不写死文字。"""
        try:
            from PIL import Image, ImageDraw, ImageFont
        except Exception:
            return []
        font_paths = [
            r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf",
            r"C:\Windows\Fonts\simsun.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            "/System/Library/Fonts/PingFang.ttc",
        ]
        path = next((p for p in font_paths if os.path.exists(p)), None)
        if not path or not self.target or self.target == "?":
            return []
        def render(text):
            try:
                size = 200
                font = ImageFont.truetype(path, size)
                im = Image.new("L", (size * (len(text) + 1), size * 2), 0)
                ImageDraw.Draw(im).text((2, 2), text, font=font, fill=255)
                a = np.array(im).astype(np.float32)
                ys, xs = np.where(a > 30)
                if len(xs) == 0:
                    return None
                return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            except Exception:
                return None
        glyph = render(self.target)
        if glyph is None:
            return []
        def canvas(wfrac):
            tw = max(6, int(round(w * wfrac)))
            th = int(round(tw * glyph.shape[0] / glyph.shape[1]))
            if th > h:
                th = int(h); tw = int(round(th * glyph.shape[1] / glyph.shape[0]))
            r = cv2.resize(glyph, (tw, th), interpolation=cv2.INTER_AREA)
            c = np.zeros((int(h), int(w)), np.float32)
            c[(int(h) - th) // 2:(int(h) - th) // 2 + th,
              (int(w) - tw) // 2:(int(w) - tw) // 2 + tw] = r
            return c
        # 极性：首帧框内字形像素与背景像素亮度对比（白字正、黑字负）
        kind = "strokepos"
        if first_frame_bgr is not None:
            gray = cv2.cvtColor(first_frame_bgr, cv2.COLOR_BGR2GRAY)
            x, y = int(self.fx), int(self.fy)
            crop = gray[y:y + int(h), x:x + int(w)]
            if crop.shape == (int(h), int(w)):
                g = canvas(0.84)
                fg = crop[g > 128]; bg = crop[g < 10]
                if len(fg) and len(bg) and fg.mean() < bg.mean():
                    kind = "strokeneg"
        self._glyph_kind = kind
        out = []
        for wfrac in (0.80, 0.88, 0.96):
            c = canvas(wfrac)
            tpl = cv2.GaussianBlur(c, (0, 0), 1).astype(np.uint8)
            out.append(dict(kind=kind, name="whole", img=tpl, off_x=0.0,
                            off_y=0.0, char_idx=-1, thresh=0.28))
            gf = c.astype(np.float32)
            edge = np.clip(cv2.magnitude(cv2.Sobel(gf, cv2.CV_32F, 1, 0, 3),
                                         cv2.Sobel(gf, cv2.CV_32F, 0, 1, 3)),
                           0, 255).astype(np.uint8)
            out.append(dict(kind="grad", name="whole", img=edge, off_x=0.0,
                            off_y=0.0, char_idx=-1, thresh=0.30))
        # 单字/半字：从中间档整串画布按字格切片，保证与整串对齐
        mid = cv2.GaussianBlur(canvas(0.84), (0, 0), 1).astype(np.uint8)
        cw = w / self.n
        for i in range(self.n):
            cx = int(round(i * cw)); cw_i = int(round((i + 1) * cw)) - cx
            cell = mid[:, cx:cx + cw_i]
            if cell.std() < 3:
                continue
            out.append(dict(kind=kind, name="char", img=cell, off_x=cx,
                            off_y=0.0, char_idx=i, thresh=0.32))
            hw = cell.shape[1] // 2
            if hw >= 5:
                out.append(dict(kind=kind, name="sub-left", img=cell[:, :hw],
                                off_x=cx, off_y=0.0, char_idx=i, thresh=0.36))
                out.append(dict(kind=kind, name="sub-right", img=cell[:, hw:],
                                off_x=cx + hw, off_y=0.0, char_idx=i, thresh=0.36))
        # 双极性：首帧背景会带偏极性判断，白字/黑字都跑，分数取高者
        out += [dict(t, kind=("strokeneg" if t["kind"] == "strokepos" else "strokepos"))
                for t in out if t["kind"].startswith("stroke")]
        return out

    # ---------- OCR 层 ----------
    def _ocr_candidates(self, frame_or_variants, passes=None, region=None):
        cands = []
        # 只生成实际要跑的增强版（旧版每帧算全部5版全图，是慢的根源之一）
        # 先限尺寸到长边720再增强，坐标按比例还原
        base = frame_or_variants["original"] if isinstance(frame_or_variants, dict) else frame_or_variants
        ox = oy = 0
        if region is not None:
            H, W = base.shape[:2]
            x1 = max(0, int(region[0])); y1 = max(0, int(region[1]))
            x2 = min(W, int(region[0] + region[2])); y2 = min(H, int(region[1] + region[3]))
            if x2 > x1 and y2 > y1:
                base = base[y1:y2, x1:x2]; ox, oy = x1, y1
        # 小字放大检测：框高<32不降采样（全图长边1440），区域图放大2倍
        cap = 256.0 if region is not None else (1440.0 if self.fh < 32 else 720.0)
        ds = min(2.0 if region is not None and self.fh < 32 else 1.0, cap / max(base.shape[:2]))
        if ds != 1.0:
            base = cv2.resize(base, None, fx=ds, fy=ds,
                              interpolation=cv2.INTER_AREA if ds < 1.0 else cv2.INTER_CUBIC)
        inv = 1.0 / ds
        variant_cache = {"original": base}
        def get_variant(name):
            if name not in variant_cache:
                variant_cache[name] = enhance_variants(base)[name]
            return variant_cache[name]
        t_start = time.time()
        for pi, (eng_name, var) in enumerate(self._ocr_plan(passes)):
            # 每帧0.3秒封顶：后续遍数只在预算内跑，第一遍结果已保留
            if pi > 0 and time.time() - t_start > 0.16:
                break
            eng = self._load_engine(
                eng_name + "-region" if region is not None and eng_name == "ocr-v6"
                else eng_name + "-smallfull" if region is None and eng_name == "ocr-v6"
                else eng_name)
            if eng is None:
                continue
            if True:
                img = get_variant(var)
                try:
                    with self._ocr_lock:
                        r = eng(img)
                except Exception as e:  # 单层失败不拖垮整帧
                    self.log(f"[警告] {eng_name}/{var} 失败: {e}")
                    continue
                if r is None or r.boxes is None or r.txts is None:
                    continue
                for box, txt, conf in zip(r.boxes, r.txts, r.scores):
                    xs = [p[0] for p in box]; ys = [p[1] for p in box]
                    bx, by = ox + min(xs) * inv, oy + min(ys) * inv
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
    def _prep_small(self, frame_bgr):
        """每帧只降采样+灰度/高通一次，后续各层复用缓存。"""
        key = id(frame_bgr)
        hit = self._cache.get("prep")
        if hit and hit[0] == key:
            return hit[1:]
        # 小字水印（框高<48）不降采样，半分辨率会把笔画压没；大框才降采样提速
        ds = 0.5 if frame_bgr.shape[1] > 900 and self.fh >= 64 else 1.0  # 字形笔画降采样就压没，全分辨率匹配
        small = cv2.resize(frame_bgr, None, fx=ds, fy=ds,
                           interpolation=cv2.INTER_AREA) if ds < 1.0 else frame_bgr
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        hp = None; grad = None  # 懒算：ROI跟踪不用高通/梯度全图
        blur = cv2.GaussianBlur(gray, (0, 0), 2)
        strokepos = cv2.subtract(gray, blur)
        strokeneg = cv2.subtract(blur, gray)
        blob = cv2.GaussianBlur(cv2.subtract(gray, blur), (0, 0), 1.5)
        blobneg = cv2.GaussianBlur(cv2.subtract(blur, gray), (0, 0), 1.5)
        self._cache["prep"] = (key, ds, gray, hp, grad, strokepos, strokeneg, blob, blobneg)
        return ds, gray, hp, grad, strokepos, strokeneg, blob, blobneg

    def _template_candidates(self, frame_bgr, names=None, kinds=None, scales=None, region=None, max_peaks=3):
        ds, gray, hp, grad, strokepos, strokeneg, blob, blobneg = self._prep_small(frame_bgr)
        ox = oy = 0
        if region is not None:
            H, W = gray.shape[:2]
            rx1 = max(0, int(region[0] * ds)); ry1 = max(0, int(region[1] * ds))
            rx2 = min(W, int((region[0] + region[2]) * ds)); ry2 = min(H, int((region[1] + region[3]) * ds))
            if rx2 <= rx1 or ry2 <= ry1:
                return []
            gray = gray[ry1:ry2, rx1:rx2]
            hp = hp[ry1:ry2, rx1:rx2] if hp is not None else None
            grad = grad[ry1:ry2, rx1:rx2] if grad is not None else None
            strokepos = strokepos[ry1:ry2, rx1:rx2]; strokeneg = strokeneg[ry1:ry2, rx1:rx2]
            blob = blob[ry1:ry2, rx1:rx2]; blobneg = blobneg[ry1:ry2, rx1:rx2]
            ox, oy = rx1 / ds, ry1 / ds
        if hp is None and kinds and "highpass" in kinds:
            hp = cv2.addWeighted(gray, 2.0, cv2.GaussianBlur(gray, (0, 0), 3), -1.0, 128)
        if grad is None and kinds and "grad" in kinds:
            gf = gray.astype(np.float32)
            grad = np.clip(cv2.magnitude(cv2.Sobel(gf, cv2.CV_32F, 1, 0, 3),
                                         cv2.Sobel(gf, cv2.CV_32F, 0, 1, 3)),
                           0, 255).astype(np.uint8)
        imgs = {"gray": gray, "highpass": hp, "grad": grad, "strokepos": strokepos, "strokeneg": strokeneg, "blob": blob, "blobneg": blobneg}
        cands = []
        for t in self.templates:
            if names is not None and not any(t["name"] == n or t["name"].startswith(n) for n in names):
                continue
            if kinds is not None and t["kind"] not in kinds:
                continue
            img = imgs.get(t["kind"])
            if img is None:
                continue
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
                for _ in range(max_peaks):
                    _, peak, _, loc = cv2.minMaxLoc(work)
                    if peak < t["thresh"]:
                        break
                    px, py = loc[0] / ds, loc[1] / ds
                    full_x = ox + px - t["off_x"] * scale
                    full_y = oy + py - t["off_y"] * scale
                    score = float(peak)
                    if t["kind"].startswith("stroke") and t["kind"] != getattr(self, "_glyph_kind", "strokepos"):
                        score *= 0.88  # 反极性只兜底，防背景假峰压过真字
                    if t["name"].startswith("sub"):
                        score *= 0.65 if "stroke" in t["kind"] else 0.80
                    elif t["name"] == "char":
                        score *= 0.80 if "stroke" in t["kind"] else 0.95
                    cands.append(Candidate(
                        full_x, full_y, self.fw * scale, self.fh * scale,
                        round(score, 4), f"template-{t['name']}/{t['kind']}",
                        "normal" if score >= 0.72 else "suspected",
                        self.target[t["char_idx"]] if 0 <= t["char_idx"] < len(self.target) else self.target,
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
        cands = sorted(cands, key=lambda c: -(c.score + (0.5 if "stroke" in c.source else 0)))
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
        mx = max(48.0, bw * 0.55 + abs(vx) * 1.5)
        my = max(36.0, bh * 1.0 + abs(vy) * 1.5)
        H, W = frame_bgr.shape[:2]
        x1 = max(0, int(bx + vx - mx)); y1 = max(0, int(by + vy - my))
        x2 = min(W, int(bx + vx + bw + mx)); y2 = min(H, int(by + vy + bh + my))
        if x2 <= x1 or y2 <= y1:
            return None
        roi_bgr = frame_bgr[y1:y2, x1:x2]
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        hp = None
        best = None
        peaks = {}
        for kind in ("gray", "highpass"):
            if kind == "highpass":
                if peaks.get("gray", 0) >= 0.80:
                    break  # 灰度已够，不算高通
                blur = cv2.GaussianBlur(gray, (0, 0), 3)
                hp = cv2.addWeighted(gray, 2.0, blur, -1.0, 128)
            img = gray if kind == "gray" else hp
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
        if peaks.get("gray", 0) < 0.35 and peak < 0.88:
            return None
        if peak < 0.35:
            return None
        return Candidate(float(px), float(py), self.fw, self.fh, round(peak, 4),
                         f"template-fast/{kind}",
                         "normal" if peak >= 0.60 else "suspected",
                         self.target, f"roi corr={peak:.3f}")

    @staticmethod
    def _has_stroke(c):
        return any("stroke" in src for src in (c.sources or [c.source]))

    def _rerank_stroke(self, kept):
        """有字形笔画证据的位置优先；纯灰度假高分（背景图案）降权。
        无文字（纯模板空填）时无字形模板，不干预。"""
        if not kept or not any(t["kind"].startswith("stroke") for t in self.templates):
            return kept
        if not any(self._has_stroke(c) for c in kept):
            return kept
        for c in kept:
            if self._has_stroke(c):
                srcs = c.sources or [c.source]
                bonus = 0.45 if any(src.startswith("template-whole") and "stroke" in src for src in srcs) \
                    else 0.25 if any(src.startswith("template-char") and "stroke" in src for src in srcs) \
                    else 0.10
                c.score = round(min(0.90, c.score + bonus), 4)
            elif c.source.startswith("template-"):
                c.score = round(max(0.05, c.score - 0.45), 4)
            c.status = "normal" if c.score >= 0.62 else "suspected"
        def raw(c):
            if "corr=" in (c.detail or ""):
                try: return float(c.detail.split("corr=")[1].split()[0])
                except Exception: pass
            return c.score
        # 字形证据优先于整坨背景峰（整坨corr天然偏高，背景纹理常>真字）
        kept.sort(key=lambda c: (0 if self._has_stroke(c) else 1, -raw(c)))
        return kept

    def _slow_path(self, frame_bgr, with_ocr=True):
        """逐级：ROI→全图整串/逐字灰度→高通→偏旁半块→象限→多尺度→OCR。
        任一级有可信候选即停，不再每帧跑完全部层（旧版慢的根源）。"""
        # 1) 字形笔画整串/单字/半字全图（背景假高分抑制：灰度模板会被
        # 首帧背景图案带偏，笔画只认字形）。强命中直接返回，不跑灰度层。
        # 整串优先：单字/半字假峰多，只在整串弱（遮挡）时才启用
        stroke = self._template_candidates(
            frame_bgr, names=("whole",),
            kinds=("strokepos", "strokeneg"), scales=(1.0,), max_peaks=3)
        if stroke and max(c.score for c in stroke) >= 0.34:
            kept = self._rerank_stroke(self.merge(list(stroke)))
            if kept and kept[0].score >= 0.75:
                return kept
        else:
            stroke = stroke + self._template_candidates(
                frame_bgr, names=("char", "sub-left", "sub-right"),
                kinds=("strokepos", "strokeneg"), scales=(1.0,), max_peaks=3)
            if stroke:
                kept = self._rerank_stroke(self.merge(list(stroke)))
                if kept and kept[0].score >= 0.75:
                    return kept
        # 2) 上一帧附近 ROI 灰度 + 全图灰度整串/逐字，合并互证
        roi = []
        if self.prev_box:
            px, py, pw, ph = self.prev_box
            vx, vy = self.velocity
            region = (px + vx - pw * 0.9, py + vy - ph * 1.8, pw * 2.8, ph * 4.6)
            roi = self._template_candidates(frame_bgr, names=("whole", "char", "sub-"),
                                            kinds=("gray",), scales=(1.0,), region=region)
        cands = roi + stroke + self._template_candidates(
            frame_bgr, names=("whole", "char"), kinds=("gray",), scales=(1.0,))
        kept = self._rerank_stroke(self.merge(cands))
        if kept and kept[0].score >= 0.72 and self._has_stroke(kept[0]) \
                and not getattr(self, '_need_anchor', False):
            return kept
        # 3) 高通整串+逐字（低对比/白字白底）
        cands += self._template_candidates(frame_bgr, names=("whole", "char"),
                                           kinds=("highpass",), scales=(1.0,))
        kept = self.merge(cands)
        if kept and kept[0].score >= 0.72 and not getattr(self, '_need_anchor', False):
            return kept
        # 3.5) 字形笔画（整串/单字/半字）：背景图案带偏灰度模板时靠笔画互证
        cands += self._template_candidates(frame_bgr, names=("whole",),
                                           kinds=("grad",), scales=(1.0,))
        kept = self.merge(cands)
        if kept and kept[0].score >= 0.72 and not getattr(self, '_need_anchor', False):
            return kept
        # 4) 偏旁半块（左/右/上/下）全图，象限只在仍无候选时
        cands += self._template_candidates(
            frame_bgr, names=("sub-left", "sub-right", "sub-top", "sub-bottom"),
            kinds=("gray",), scales=(1.0,), max_peaks=2)
        kept = self.merge(cands)
        if kept and kept[0].score >= 0.68 and not getattr(self, '_need_anchor', False):
            return kept
        cands += self._template_candidates(frame_bgr, names=("sub-tl", "sub-tr", "sub-bl", "sub-br"),
                                           kinds=("gray", "highpass"),
                                           scales=(1.0,), max_peaks=2)
        kept = self.merge(cands)
        if (not kept or kept[0].score < 0.55) and self.template_scales != (1.0,):
            cands += self._template_candidates(
                frame_bgr, names=("whole", "char"),
                scales=tuple(x for x in self.template_scales if x != 1.0))
            kept = self.merge(cands)
        if with_ocr and self.technique != "template" and (not kept or kept[0].score < 0.62 or getattr(self, '_need_anchor', False)):  # 切镜/关键帧强制OCR锚点，防模板假高分误锁
            cands += self._ocr_candidates(frame_bgr)
            kept = self.merge(cands)
        return self._rerank_stroke(kept)

    def _finish(self, kept, frame_shape=None):
        # 框大小以用户框选为准全局锁定：只算位置，不改大小
        for c in kept:
            c.w, c.h = self.fw, self.fh
        if not kept:
            # 每帧必须有框：无候选时用上一帧/首帧位置框住并报异常（疑似）
            bx, by = (self.prev_box[0], self.prev_box[1]) if self.prev_box else (self.fx, self.fy)
            pred = Candidate(float(bx), float(by), self.fw, self.fh, 0.30,
                             "prev-predicted", "suspected", self.target,
                             "未找到可信位置，按上一帧位置框住，请检查")
            pred.sources = [pred.source]
            kept = [pred]
        strong = [c for c in kept if c.score >= 0.85
                  and any(src.startswith("ocr-") for src in c.sources)]
        if strong:
            anchor = max(strong, key=lambda c: c.score)
            kept = [c for c in kept
                    if c is anchor or iou(c, anchor) > 0.2 or c.score >= 0.88]
        # 连续性重排：近预测位置加分，远离且证据弱降分（防19-25秒子块误锁跳走）
        if self.prev_box and kept:
            px, py, pw, ph = self.prev_box
            ex, ey = px + self.velocity[0], py + self.velocity[1]
            for c in kept:
                d = ((c.x - ex) ** 2 + (c.y - ey) ** 2) ** 0.5
                if d < 0.8 * pw:
                    c.score = round(min(0.97, c.score + 0.08), 4)
                elif d < 1.2 * pw:
                    c.score = round(min(0.97, c.score + 0.04), 4)
                elif d > 4 * pw and c.score < 0.95:
                    c.score = round(max(0.05, c.score - 0.25), 4)
                elif d > 2 * pw and c.score < 0.95:
                    c.score = round(max(0.05, c.score - 0.12), 4)
                elif d > 2 * pw and "sub-" in c.source:
                    c.score = round(max(0.05, c.score - 0.10), 4)
            kept.sort(key=lambda c: -c.score)
        if any(c.status == "normal" for c in kept):
            status = "normal"
        elif kept:
            status = "suspected"
        else:
            status = "unrecognized"
        if kept:
            top = kept[0]
            # 只用可信候选更新上一帧位置，速度钳制，弱/错候选不污染轨迹
            if top.score >= 0.62:
                accept = True
                if self.prev_box:
                    vx = top.x - self.prev_box[0]; vy = top.y - self.prev_box[1]
                    cap = max(35.0, self.fw * 0.5)
                    if abs(vx) <= cap and abs(vy) <= cap:
                        ovx, ovy = self.velocity
                        self.velocity = (max(-30.0, min(30.0, 0.6 * ovx + 0.4 * vx)),
                                         max(-30.0, min(30.0, 0.6 * ovy + 0.4 * vy)))
                    elif top.score >= 0.90 and not any("sub-" in src for src in top.sources):
                        self.velocity = (0.0, 0.0)  # 强证据跳变：新位置为起点
                    else:
                        accept = False  # 弱证据远跳：不污染轨迹，保留预测位置
                if accept:
                    self.prev_box = (top.x, top.y, top.w, top.h)
                    self._reliable_box = self.prev_box
        self.last_candidates = list(kept)  # 截断前候选供轨迹锚点
        # 每帧最多框数：正常一框；多框只保留分数够像的额外位置
        if len(kept) > 1:
            kept = [kept[0]] + [c for c in kept[1:] if c.score >= 0.55]
        kept = kept[:self.max_boxes]
        # 低分/位置不可信报异常（橙色疑似），不冒充正常
        for c in kept:
            if c.score < 0.62:
                c.status = "suspected"
        if any(c.status == "normal" for c in kept):
            status = "normal"
        elif kept:
            status = "suspected"
        return status, kept

    def _stroke_support(self, frame_bgr, box):
        """框位置附近字形笔画最高分（整串/单字/半字，半字遮挡也能过）。"""
        if not any(t["kind"].startswith("stroke") for t in self.templates):
            return 1.0
        x, y, w, h = box
        region = (x - w * 0.35, y - h * 0.8, w * 1.7, h * 2.6)
        cands = self._template_candidates(
            frame_bgr, names=("whole", "char", "sub-left", "sub-right"),
            kinds=("strokepos", "strokeneg"), scales=(1.0,), region=region,
            max_peaks=2)
        near = [c.score for c in cands
                if abs(c.x - x) < 10 and abs(c.y - y) < 8]
        return max(near) if near else 0.0

    def _predicted(self):
        if self.prev_box:
            return (self.prev_box[0] + self.velocity[0],
                    self.prev_box[1] + self.velocity[1])
        return (self.fx, self.fy)

    def _accept_pos(self, x, y, score, source, detail=""):
        c = Candidate(float(x), float(y), self.fw, self.fh, round(float(score), 4),
                      source, "normal" if score >= 0.62 else "suspected",
                      self.target, detail)
        c.sources = [source]
        # 速度：最近接受位置差分中位数，抗单帧抖动
        self._pos_hist.append((self.frame_index, float(x), float(y)))
        self._pos_hist = self._pos_hist[-12:]
        if len(self._pos_hist) >= 5:
            diffs = []
            for (t1, x1, y1), (t2, x2, y2) in zip(self._pos_hist, self._pos_hist[1:]):
                if t2 > t1:
                    diffs.append(((x2 - x1) / (t2 - t1), (y2 - y1) / (t2 - t1)))
            if diffs:
                vx = float(np.median([d[0] for d in diffs]))
                vy = float(np.median([d[1] for d in diffs]))
                self.velocity = (max(-35.0, min(35.0, vx)), max(-35.0, min(35.0, vy)))
        self.prev_box = (float(x), float(y), self.fw, self.fh)
        self._reliable_box = self.prev_box
        self._miss_streak = 0
        self._jump_hist = []
        return c

    def _roi_track(self, frame_bgr):
        """段内跟踪：预测位附近灰度+字形联合评分图取峰，偏离线拒绝。
        单一灰度假高分（背景）无字形支持时不接受，防误锁乱跳。"""
        px, py = self._predicted()
        gate_x = max(20.0, 0.4 * self.fw)
        gate_y = max(14.0, 0.65 * self.fh)
        H, W = frame_bgr.shape[:2]
        cx1 = max(0, int(px - gate_x - 4)); cy1 = max(0, int(py - gate_y - 4))
        cx2 = min(W, int(px + self.fw + gate_x + 4))
        cy2 = min(H, int(py + self.fh + gate_y + 4))
        crop = frame_bgr[cy1:cy2, cx1:cx2]
        if crop.shape[0] < self.fh or crop.shape[1] < self.fw:
            return None
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        d = gray.astype(np.float32) - cv2.GaussianBlur(gray, (0, 0), 2).astype(np.float32)
        imgs = {"gray": gray,
                "blob": cv2.GaussianBlur(cv2.subtract(gray, cv2.GaussianBlur(gray, (0, 0), 2)), (0, 0), 1.5),
                "blobneg": cv2.GaussianBlur(cv2.subtract(cv2.GaussianBlur(gray, (0, 0), 2), gray), (0, 0), 1.5),
                "strokepos": np.clip(d, 0, 255).astype(np.uint8),
                "strokeneg": np.clip(-d, 0, 255).astype(np.uint8)}
        maps = {}
        for t in self.templates:
            if t["name"] != "whole" or t["kind"] not in imgs:
                continue
            if t.get("flip"):
                continue
            tpl = t["img"]
            if tpl.shape[0] > gray.shape[0] or tpl.shape[1] > gray.shape[1]:
                continue
            if tpl.std() < 3:
                continue
            res = cv2.matchTemplate(imgs[t["kind"]], tpl, cv2.TM_CCOEFF_NORMED)
            if t["kind"] == "gray":
                maps["gray"] = res
            elif t["kind"] in ("blob", "blobneg"):
                maps["blob"] = res if "blob" not in maps else np.maximum(maps["blob"], res)
            else:
                # 字形峰位校正偏移：平移评分图
                ox, oy = int(round(self._stroke_offset[0])), int(round(self._stroke_offset[1]))
                if ox or oy:
                    shifted = np.full_like(res, -1.0)
                    sx1, sy1 = max(0, ox), max(0, oy)
                    sx2 = min(res.shape[1], res.shape[1] + ox)
                    sy2 = min(res.shape[0], res.shape[0] + oy)
                    if sx2 > sx1 and sy2 > sy1:
                        shifted[sy1:sy2, sx1:sx2] = res[sy1-oy:sy2-oy, sx1-ox:sx2-ox]
                    res = shifted
                maps["stroke"] = res if "stroke" not in maps else np.maximum(maps["stroke"], res)
        if not maps:
            return None
        shape = next(iter(maps.values())).shape
        gray_m = maps.get("gray", np.zeros(shape, np.float32))
        stroke_m = maps.get("stroke", np.zeros(shape, np.float32))
        blob_m = maps.get("blob", np.zeros(shape, np.float32))
        has_stroke = "stroke" in maps
        if self.blob_mode:
            # 整坨：模糊整块相关为主，灰度为辅，不看逐字笔画
            combined = 0.85 * stroke_m + 0.45 * gray_m + 0.25 * blob_m
        else:
            combined = 0.45 * gray_m + 0.85 * stroke_m if has_stroke else gray_m
        # 只在预测门内取峰，距离惩罚
        ys, xs = np.mgrid[0:shape[0], 0:shape[1]]
        dx = (xs + cx1 - px) / gate_x
        dy = (ys + cy1 - py) / gate_y
        dist2 = dx * dx + dy * dy
        score_m = combined - 0.05 * dist2
        score_m[dist2 > 1.0] = -9
        _, peak, _, loc = cv2.minMaxLoc(score_m)
        x, y = cx1 + loc[0], cy1 + loc[1]
        g = float(gray_m[loc[1], loc[0]])
        st = float(stroke_m[loc[1], loc[0]]) if has_stroke else 0.0
        cand = Candidate(float(x), float(y), self.fw, self.fh,
                         round(min(0.95, max(g, 0.35 + st)), 4),
                         "template-roi", "normal", self.target,
                         f"corr={st:.3f} gray={g:.3f}")
        cand.sources = [cand.source]
        self.last_candidates = [cand]
        bl = float(blob_m[loc[1], loc[0]])
        accept = (g >= 0.62 and (not has_stroke or st >= 0.24)) or st >= 0.34 \
            or (g >= 0.50 and st >= 0.30) or (self.blob_mode and bl >= 0.55 and g >= 0.45)
        if not accept:
            return None
        bx = 0.7 * x + 0.3 * px
        by = 0.7 * y + 0.3 * py
        score = max(0.66, min(0.95, 0.45 * g + 0.85 * st + 0.25))
        src = "template-blob" if self.blob_mode else "template-roi"
        return self._accept_pos(bx, by, score, src,
                                f"corr={max(st, bl):.3f} gray={g:.3f} blob={bl:.3f}")

    def _miss_frame(self, frame_bgr, full_cands_fn, full_after=1):
        """漏识别/疑似跳段：先按匀速预测补框；连续漏>=2帧才全图找新段候选，
        新位置持续>=5帧且沿新线匀速、证据强，才 provisional 换段；
        最终由离线轨迹确认，单帧/几帧乱跳不换段。"""
        px, py = self._predicted()
        H, W = frame_bgr.shape[:2]
        px = min(max(px, 0.0), max(0.0, W - self.fw))
        py = min(max(py, 0.0), max(0.0, H - self.fh))
        self._miss_streak += 1
        pred = Candidate(float(px), float(py), self.fw, self.fh, 0.55,
                         "trajectory-predicted", "suspected", self.target,
                         "匀速预测补框")
        pred.sources = [pred.source]
        if self._miss_streak >= full_after and (full_after == 1 or (self._miss_streak - full_after) % 3 == 0):
            full = full_cands_fn()
            if full:
                self.last_candidates = list(full)
                top = full[0]
                raw = 0.0
                if "corr=" in (top.detail or ""):
                    try:
                        raw = float(top.detail.split("corr=")[1].split()[0])
                    except Exception:
                        pass
                ocr_top = any("/" in src and "template" not in src
                              for src in (top.sources or [top.source]))
                # 模板背景峰corr常达0.6+，须更高才算强；OCR整串命中是硬证据
                _pk = (round(top.x / 8), round(top.y / 8))
                self._peak_counts[_pk] = self._peak_counts.get(_pk, 0) + 1
                # 同一位置反复成峰=固定背景，不算跳段强证据
                strong = ((top.score >= 0.80 and raw >= 0.65)
                          and self._peak_counts[_pk] < 8) or \
                    (ocr_top and top.score >= 0.70)
                if strong and (abs(top.x - px) > 0.5 * self.fw
                               or abs(top.y - py) > 0.9 * self.fh):
                    self._jump_hist.append((self.frame_index, top.x, top.y))
                    self._jump_hist = self._jump_hist[-6:]
                    # OCR整串命中：2帧一致即换段（切镜后OCR常只命中头几帧，
                    # 等5帧会被背景峰冲掉）；模板仍须5帧持续
                    if not ocr_top and self.frame_index - self._last_jump_frame < 10:
                        need = 999
                    elif ocr_top and top.score >= 0.85:
                        need = 2
                    elif raw >= 0.65:
                        need = 2
                    else:
                        need = 5
                    if len(self._jump_hist) >= need:
                        hs = self._jump_hist[-need:]
                        vxs = [(hs[i+1][1]-hs[i][1]) / max(1, hs[i+1][0]-hs[i][0])
                               for i in range(len(hs) - 1)]
                        vys = [(hs[i+1][2]-hs[i][2]) / max(1, hs[i+1][0]-hs[i][0])
                               for i in range(len(hs) - 1)]
                        # 静止峰不是跳段：移动水印新段有速度，固定背景峰不动
                        _hs6 = self._jump_hist[-6:]
                        _vx6 = [(_hs6[i+1][1]-_hs6[i][1]) / max(1, _hs6[i+1][0]-_hs6[i][0])
                                for i in range(len(_hs6) - 1)]
                        _vy6 = [(_hs6[i+1][2]-_hs6[i][2]) / max(1, _hs6[i+1][0]-_hs6[i][0])
                                for i in range(len(_hs6) - 1)]
                        if not ocr_top and len(_hs6) >= 2 \
                                and abs(np.median(_vx6)) < 0.8 \
                                and abs(np.median(_vy6)) < 0.8:
                            pass
                        elif (max(vxs) - min(vxs) < 6 and max(vys) - min(vys) < 6
                                and abs(np.median(vxs)) <= 35
                                and abs(np.median(vys)) <= 35):
                            # 新段持续成立：换段，速度重置为新线速度
                            self.velocity = (float(np.median(vxs)),
                                             float(np.median(vys)))
                            self._pos_hist = [(t, x, y) for t, x, y in hs]
                            self._last_jump_frame = self.frame_index
                            self._cut_since_jump = False
                            return self._accept_pos(top.x, top.y,
                                                    max(top.score, 0.66),
                                                    top.source, "跳段持续确认")
                else:
                    self._jump_hist = []
        # 预测补框也推进位置（沿线走），但不更新速度
        self.prev_box = (float(px), float(py), self.fw, self.fh)
        return pred


    def _ocr_verify(self, frame_bgr, px, py):
        """预测位框内小模型读字确认（不跑检测）：段内匀速跟随的OCR证据，
        通用任意方向/换向/跳段，读不到才区域/全图检测找新段。"""
        eng = self.engines.get("rec-small") or self.engines.get("rec-only")
        if eng is None or not self.target:
            return 0.0
        txt, conf = ocr_crop_text(eng, frame_bgr, (px, py, self.fw, self.fh), fast=True)
        hyps = text_match_hypotheses(txt, self.target)
        if not hyps:
            return 0.0
        return max(h[2] for h in hyps) * (0.5 + 0.5 * conf)

    def _ocr_grid(self, frame_bgr, px, py):
        """预测位附近框内读字网格搜索（纯OCR换向/偏移找回，不跑检测模型）。"""
        best = (0.0, px, py)
        for dx, dy in [(0.5,0),(-0.5,0),(0,1),(0,-1),(1,0),(-1,0)]:
            x, y = px + dx * self.fw, py + dy * self.fh
            sc = self._ocr_verify(frame_bgr, x, y)
            if sc > best[0]:
                best = (sc, x, y)
            if best[0] >= 0.70:
                break
        return best

    def reset_state(self):
        """修正重识别反向第二遍：清跟踪状态，模板/模型保留。"""
        self.prev_box = None
        self.velocity = (0.0, 0.0)
        self.frame_index = -1
        self._reliable_box = None
        self._miss_streak = 0
        self._prev_small = None
        self._pos_hist = []
        self._jump_hist = []
        self._last_jump_frame = -999
        self._cut_since_jump = False
        self._peak_counts = {}
        self._ocr_offset = None
        self.last_candidates = []
        self.last_cut = False

    def recognize_frame(self, frame_bgr):
        t0 = time.time()
        self._cache = {}
        self.frame_index += 1
        small = cv2.resize(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), (160, 120))
        self.last_cut = bool(self._prev_small is not None and
                             np.mean(cv2.absdiff(small, self._prev_small)) > 25)
        self._prev_small = small
        if self.last_cut and self.frame_index > self._last_jump_frame:
            self._cut_since_jump = True
        self._need_anchor = False
        if self.frame_index == 0:
            c = self._accept_pos(self.fx, self.fy, 1.0, "first-box", "首帧用户框选")
            self.last_candidates = [c]
            status, kept = "normal", [c]
            self.last_path = "first"
        elif self.technique == "ocr" and not self.blob_mode:
            self.path_counts["ocr"] += 1
            self.last_path = "ocr"
            px, py = self._predicted()
            if self.frame_index % 2 == 1 and self._miss_streak == 0 and self.prev_box:
                c = self._accept_pos(px, py, 0.66, "ocr-verify",
                                     "隔帧读字确认，中间帧匀速补")
                self.last_candidates = [c]
                self.last_ms = (time.time() - t0) * 1000
                return "normal", [c]
            vscore = self._ocr_verify(frame_bgr, px, py)
            if vscore >= 0.55:
                c = self._accept_pos(px, py, max(0.66, vscore),
                                     "ocr-verify", f"框内读字确认{vscore:.2f}")
                self.last_candidates = [c]
                self.last_ms = (time.time() - t0) * 1000
                return "normal", [c]
            gscore, gx, gy = self._ocr_grid(frame_bgr, px, py)
            if gscore >= 0.55:
                c = self._accept_pos(gx, gy, max(0.66, gscore),
                                     "ocr-grid", f"框内读字网格{gscore:.2f}")
                self.last_candidates = [c]
                self.last_ms = (time.time() - t0) * 1000
                return "normal", [c]
            cands = []
            cands = self._calibrate_ocr(cands)
            self.last_candidates = list(cands)
            gate_x, gate_y = max(26.0, 0.5 * self.fw), max(18.0, 1.0 * self.fh)
            near = [c for c in cands if abs(c.x - px) <= gate_x
                    and abs(c.y - py) <= gate_y and c.score >= 0.55]
            if near:
                top = max(near, key=lambda c: c.score
                          - 0.3 * (((c.x-px)/gate_x)**2 + ((c.y-py)/gate_y)**2))
                bx = 0.65 * top.x + 0.35 * px
                by = 0.65 * top.y + 0.35 * py
                kept = [self._accept_pos(bx, by, max(top.score, 0.66),
                                         top.source, top.detail)]
                status = "normal"
            else:
                def full_ocr():
                    # 全图OCR分3横带轮跑，单帧不叠加整图耗时；离线回填补齐
                    H, W = frame_bgr.shape[:2]
                    band = max(0, (self._miss_streak - 3) // 3) % 3
                    y0 = band * H / 3 - self.fh
                    fc = self._calibrate_ocr(self._ocr_candidates(
                        frame_bgr, region=(0, y0, W, H / 3 + 2 * self.fh)))
                    return self.merge(fc) if fc else []
                kept = [self._miss_frame(frame_bgr, full_ocr, full_after=12)]
                status = kept[0].status
        else:
            spot = (self.technique == "hybrid" and self.spot_check_every
                    and self.frame_index > 0
                    and self.frame_index % self.spot_check_every == 0)
            tracked = None if self._force_slow else self._roi_track(frame_bgr)
            if spot and tracked is not None and tracked.score < 0.70:
                # 混合抽查：跟踪弱且预测位读不到目标字才转全图找新位置；
                # 跟踪强时小字读不出不强制全图（慢且易被背景峰带偏）
                px, py = self._predicted()
                # 只抽查记录，不强制全图：漏帧路径本身会全图找新段，
                # 强制全图既慢又易被固定背景峰带偏
                self._ocr_verify(frame_bgr, px, py)
            if tracked is not None:
                self.path_counts["fast"] += 1
                self.last_path = "fast"
                kept = [tracked]
                status = tracked.status
            else:
                self.path_counts["slow"] += 1
                self.last_path = "slow"
                was_force = self._force_slow
                self._force_slow = False
                def full_search():
                    # 混合：先OCR找新段（整串命中即硬证据，不再叠模板耗时）；
                    # OCR弱才跑模板全图。字形双极性都跑（首帧极性判断会被背景带偏）
                    if self.technique == "hybrid" and (
                            self._miss_streak <= 2 or self._miss_streak % 8 == 0
                            or self.last_cut):
                        # OCR全图贵：漏帧头2帧+每4帧跑，中间帧模板+匀速预测补
                        ocr_c = self._calibrate_ocr(self._ocr_candidates(frame_bgr))
                        strong_ocr = [c for c in ocr_c if c.score >= 0.85]
                        if strong_ocr:
                            return self.merge(ocr_c)
                    else:
                        ocr_c = []
                    half = cv2.resize(frame_bgr, None, fx=0.5, fy=0.5,
                                      interpolation=cv2.INTER_AREA)
                    kinds = ("blob", "blobneg", "strokepos", "strokeneg") \
                        if self.blob_mode else ("strokepos", "strokeneg")
                    kept_full = self._template_candidates(
                        half, names=("whole",), kinds=kinds, scales=(0.5,),
                        max_peaks=5)
                    for c in kept_full:
                        c.x *= 2; c.y *= 2
                    kept_full = self._rerank_stroke(self.merge(kept_full)) if kept_full else []
                    ox, oy = self._stroke_offset
                    for c in kept_full:
                        if any("stroke" in src for src in (c.sources or [c.source])):
                            c.x += ox; c.y += oy
                    if ocr_c:
                        kept_full = self.merge(ocr_c + kept_full)
                        # OCR候选排前：模板分数经加分封顶0.9会压过真OCR
                        kept_full.sort(key=lambda c: (
                            0 if any("/" in src and "template" not in src
                                     for src in (c.sources or [c.source])) else 1,
                            -c.score))
                    return kept_full
                if was_force:
                    # OCR抽查不符：全图找一次，强候选在线附近才纠正
                    full = full_search()
                    self.last_candidates = list(full)
                    px, py = self._predicted()
                    near = [c for c in full if abs(c.x - px) <= 0.25 * self.fw
                            and abs(c.y - py) <= 0.6 * self.fh]
                    if near:
                        top = near[0]
                        kept = [self._accept_pos(top.x, top.y,
                                                 max(top.score, 0.66),
                                                 top.source, top.detail)]
                    else:
                        kept = [self._miss_frame(frame_bgr, lambda: full)]
                    status = kept[0].status
                else:
                    kept = [self._miss_frame(frame_bgr, full_search)]
                    status = kept[0].status
        # 每帧框数>1：额外强候选保留（正常帧仍一框）
        if self.max_boxes > 1 and len(self.last_candidates) > 1:
            main = kept[0]
            extras = [c for c in self.last_candidates
                      if c.score >= 0.72
                      and (abs(c.x - main.x) > 0.6 * self.fw
                           or abs(c.y - main.y) > 0.9 * self.fh)]
            for c in extras[:self.max_boxes - 1]:
                c.w, c.h = self.fw, self.fh
                kept.append(c)
        self.last_ms = (time.time() - t0) * 1000
        return status, kept

    def _calibrate_ocr(self, cands):
        """OCR框与用户框的系统偏移用首个近首帧候选标定后统一校正。"""
        if self._ocr_offset is None and cands and self.frame_index <= 2:
            near = [c for c in cands if abs(c.x - self.fx) < 0.8 * self.fw
                    and abs(c.y - self.fy) < 1.5 * self.fh and c.score >= 0.6]
            if near:
                b = max(near, key=lambda c: c.score)
                self._ocr_offset = (self.fx - b.x, self.fy - b.y)
        if self._ocr_offset:
            ox, oy = self._ocr_offset
            for c in cands:
                c.x += ox; c.y += oy
        for c in cands:
            c.w, c.h = self.fw, self.fh
            if not c.sources:
                c.sources = [c.source]
        return cands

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
            img = imread_unicode(os.path.join(input_path, f))
            if img is not None:
                yield i, img, 0.0
        return
    if input_path.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")):
        img = imread_unicode(input_path)
        if img is not None:
            yield 0, img, 0.0
        return
    cap = cv2.VideoCapture(win_short_path(input_path))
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



def _frame_files(input_path):
    return sorted(f for f in os.listdir(input_path)
                  if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")))

def get_frame_at(input_path, idx):
    """取指定帧（修正锚帧模板来源）。"""
    if os.path.isdir(input_path):
        files = _frame_files(input_path)
        return imread_unicode(os.path.join(input_path, files[idx])) if 0 <= idx < len(files) else None
    if input_path.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")):
        return imread_unicode(input_path)
    cap = cv2.VideoCapture(win_short_path(input_path))
    if not cap.isOpened():
        raise SystemExit(f"打不开输入: {input_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None

def iter_indices(input_path, indices):
    """按给定帧号顺序（可递减）逐帧产出 (帧号, BGR, fps)。"""
    if os.path.isdir(input_path):
        files = _frame_files(input_path)
        for i in indices:
            if 0 <= i < len(files):
                img = imread_unicode(os.path.join(input_path, files[i]))
                if img is not None:
                    yield i, img, 0.0
        return
    if input_path.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")):
        img = imread_unicode(input_path)
        if img is not None and indices:
            yield indices[0], img, 0.0
        return
    cap = cv2.VideoCapture(win_short_path(input_path))
    if not cap.isOpened():
        raise SystemExit(f"打不开输入: {input_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    ascending = len(indices) < 2 or indices[1] > indices[0]
    if ascending and indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, indices[0])
        want = set(indices); last = indices[-1]; i = indices[0]
        while i <= last:
            ok, frame = cap.read()
            if not ok:
                break
            if i in want:
                yield i, frame, fps
            i += 1
    else:
        for i in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = cap.read()
            if ok:
                yield i, frame, fps
    cap.release()

def refine_trajectory(results, all_cands, cuts, box, target, max_boxes):
    """轨迹锁定：匀速段约10秒才跳段，切镜不是跳段。段内只沿线走，
    偏离候选拒绝，漏帧匀速补框；跳段须新位置持续>=5帧沿新线匀速才确认，
    确认前4帧双框（旧预测+新位置），第5帧起单框新段。"""
    if not results:
        return results
    n = len(results)
    fw, fh = float(box[2]), float(box[3])
    gate_x = max(16.0, 0.22 * fw)
    gate_y = max(12.0, 0.6 * fh)
    # 全图候选固定峰计数：同一位置反复出现=固定背景，锚点降权
    from collections import Counter
    _peak_cnt = Counter()
    for _cands in all_cands:
        for _c in _cands:
            _peak_cnt[(round(_c.x / 8), round(_c.y / 8))] += 1
    # 锚点：在线接受位为主；疑似/漏帧的全图候选作跳段证据
    anchors = []
    for i in range(n):
        pts = []
        res = results[i]["candidates"][:1]
        if res and res[0].source not in ("trajectory-predicted", "prev-predicted"):
            # 在线已接受位是强锚点，离线不许被全图背景峰推翻
            pts.append((float(res[0].x), float(res[0].y), float(res[0].score) * 3.0))
        elif res:
            # 在线匀速预测位作弱锚点，保留已确认段的走向
            pts.append((float(res[0].x), float(res[0].y), 0.35))
        if results[i]["status"] != "normal" or not pts:
            for c in all_cands[i] if i < len(all_cands) else []:
                srcs = c.sources or [c.source]
                if ((any("stroke" in src or "blob" in src for src in srcs) and c.score >= 0.60)
                        or (any("/" in src and "template" not in src for src in srcs)
                            and c.score >= 0.55)):
                    raw = float(c.score)
                    if "corr=" in (c.detail or ""):
                        try: raw = float(c.detail.split("corr=")[1].split()[0])
                        except Exception: pass
                    if any("strokeneg" in src for src in srcs):
                        raw *= 0.72
                    if not any("stroke" in src for src in srcs):
                        raw *= 0.45  # 纯整坨背景峰corr偏高，锚点降权
                    if any("/" in src and "template" not in src for src in srcs):
                        raw *= 3.0  # OCR整串命中是硬证据，轨迹必须过它
                    raw = max(0.0, raw - 0.30) * 3.0  # 拉开真峰与背景峰差距
                    if _peak_cnt[(round(c.x / 8), round(c.y / 8))] >= 15:
                        raw *= 0.20
                    pts.append((float(c.x), float(c.y), raw))
        pts.sort(key=lambda q: -q[2])
        kept = []
        for q in pts:
            if all(abs(q[0]-k[0]) > 8 or abs(q[1]-k[1]) > 8 for k in kept):
                kept.append(q)
        anchors.append(kept[:4])
    anchors[0] = [(float(box[0]), float(box[1]), 1.0)]

    segments = []
    s = 0
    start_pt = (float(box[0]), float(box[1]))
    anchor_t = 0
    transition_until = 0  # 新段确认帧：此前为往前倒的双框过渡帧
    while s < n and len(segments) < 60:
        # 候选线：过段起点，速度由后续锚点定（采样步长控量）
        lines = {(0.0, 0.0)}
        horizons = [d for d in (3, 5, 8, 12, 20, 30, 45, 60, 90, 120, 180,
                                240, 360, 480, 720, 960, 1200) if anchor_t + d < n]
        for d in horizons:
            t2 = anchor_t + d
            for (x2, y2, sc) in anchors[t2]:
                vx = (x2 - start_pt[0]) / d
                vy = (y2 - start_pt[1]) / d
                if abs(vx) <= 35 and abs(vy) <= 35:
                    lines.add((round(vx * 4) / 4, round(vy * 4) / 4))
        # 锚点数组化评分
        best = None
        for (vx, vy) in lines:
            x0 = start_pt[0] - vx * anchor_t
            y0 = start_pt[1] - vy * anchor_t
            inl = {}
            gap = 0; end = s; last = s - 1
            for t in range(s, n):
                px, py = x0 + vx * t, y0 + vy * t
                hit = None
                for (x, y, sc) in anchors[t]:
                    if abs(x - px) <= gate_x and abs(y - py) <= gate_y:
                        if hit is None or sc > hit[2]:
                            hit = (x, y, sc)
                if hit:
                    inl[t] = hit; gap = 0; last = t; end = t + 1
                else:
                    gap += 1
                    if gap >= 10 and t - s >= 10:
                        end = last + 1
                        break
            else:
                end = n
            cover = sum(inl[t][2] for t in inl if t < end)
            missing = max(0, (end - s) - len([t for t in inl if t < end]))
            score = cover + 0.02 * (end - s) - 0.03 * missing
            # 跨切镜仍纹丝不动的线=固定背景/角标，不是移动水印
            if abs(vx) < 0.8 and abs(vy) < 0.8 and end - s > 20 \
                    and any(cuts[t] for t in range(s + 1, min(end, len(cuts)))):
                score -= 2.00 * (end - s)
            if best is None or score > best[0]:
                best = (score, vx, x0, vy, y0, end, inl)
        if best is None or best[5] <= s:
            vx = segments[-1][2] if segments else 0.0
            vy = segments[-1][4] if segments else 0.0
            segments.append((s, n, vx, start_pt[0] - vx * anchor_t,
                             vy, start_pt[1] - vy * anchor_t, {}, transition_until))
            break
        _, vx, x0, vy, y0, end, inl = best
        # inlier重拟合两轮
        for _ in range(2):
            pts = [(t, inl[t][0], inl[t][1]) for t in sorted(inl) if t < end]
            if len(pts) >= 3 and pts[-1][0] > pts[0][0]:
                ts = np.array([q[0] for q in pts], float)
                vx, x0 = [float(v) for v in np.polyfit(ts, [q[1] for q in pts], 1)]
                vy, y0 = [float(v) for v in np.polyfit(ts, [q[2] for q in pts], 1)]
                inl = {t: v for t, v in inl.items()
                       if abs(v[0] - (x0 + vx * t)) <= gate_x
                       and abs(v[1] - (y0 + vy * t)) <= gate_y}
        if s == 0:
            dx = float(box[0]) - x0; dy = float(box[1]) - y0
            if abs(dx) <= 0.5 * fw and abs(dy) <= fh:
                x0 += dx; y0 += dy
        inl = {t: v for t, v in inl.items() if t < end}
        if end >= n:
            segments.append((s, n, vx, x0, vy, y0, inl, transition_until))
            break
        # 新段：持续>=5帧的强锚点串
        # 新段多候选竞争：比未来匀速线覆盖，不取第一个持续背景峰
        nxt = None; nxt_score = -1
        old_x, old_y = x0 + vx * end, y0 + vy * end
        for t in range(end, min(n, end + 12)):
            for (x, y, sc) in anchors[t]:
                for d in (5, 10, 20, 40, 80, 160, 320):
                    if t + d >= n: continue
                    for (x2, y2, sc2) in anchors[t+d]:
                        vx2, vy2 = (x2-x)/d, (y2-y)/d
                        if abs(vx2) > 35 or abs(vy2) > 35: continue
                        cover = 0.0; hits = 0; span = min(n, t+max(30, d))
                        for t2 in range(t, span):
                            px2, py2 = x+vx2*(t2-t), y+vy2*(t2-t)
                            hit = [q[2] for q in anchors[t2] if abs(q[0]-px2) <= gate_x and abs(q[1]-py2) <= gate_y]
                            if hit: cover += max(hit); hits += 1
                        val = cover - 0.02*(t-end) - 3.0*float(np.log1p(((x-old_x)**2+(y-old_y)**2)**0.5/max(1.0,fw)))
                        if abs(vx2) < 0.8 and abs(vy2) < 0.8 and any(
                                cuts[t2] for t2 in range(t, min(n, t + 90, len(cuts)))):
                            val -= 1.20 * min(90, n - t)  # 跨切镜不动=固定背景
                        if hits >= 5 and val > nxt_score:
                            nxt_score = val; nxt = (t, x, y)
                # 静止线也竞争
                cover = sum(max([q[2] for q in anchors[t2] if abs(q[0]-x) <= gate_x and abs(q[1]-y) <= gate_y], default=0) for t2 in range(t, min(n, t+30)))
                val = cover - 0.02*(t-end) - 3.0*float(np.log1p(((x-old_x)**2+(y-old_y)**2)**0.5/max(1.0,fw)))
                if any(cuts[t2] for t2 in range(t + 1, min(n, t + 90, len(cuts)))):
                    val -= 1.20 * min(90, n - t)  # 跨切镜不动=固定背景
                if val > nxt_score:
                    nxt_score = val; nxt = (t, x, y)
        if nxt is None:
            segments.append((s, n, vx, x0, vy, y0, inl, transition_until))
            break
        # 往前倒：旧段到最后准确帧(end)，中间帧双框，新段从end起
        # 用新线外推回填，nxt[0]为确认帧，其后单框
        segments.append((s, end, vx, x0, vy, y0, inl, transition_until))
        s = end
        anchor_t = nxt[0]
        transition_until = end + 4  # 确认前双框
        start_pt = (nxt[1], nxt[2])

    for idx, (s, e, vx, x0, vy, y0, inl, trans_until) in enumerate(segments):
        ratio = len(inl) / max(1, e - s)
        gap_run = 0
        for t in range(s, e):
            px, py = x0 + vx * t, y0 + vy * t
            if t in inl:
                ax, ay, asc = inl[t]
                bx, by = 0.7 * ax + 0.3 * px, 0.7 * ay + 0.3 * py
                gap_run = 0
                status, src, score = "normal", "trajectory-locked", max(0.66, min(0.95, asc))
            else:
                bx, by = px, py
                gap_run += 1
                status = "normal" if (gap_run <= 5 and ratio >= 0.5) else "suspected"
                src = "trajectory-predicted"
                score = 0.66 if status == "normal" else 0.55
            main = Candidate(float(bx), float(by), fw, fh, round(float(score), 4),
                             src, status, target, "匀速轨迹锁定")
            main.sources = [src]
            cands = [main]
            if idx > 0 and t < trans_until:
                ps, pe, pvx, px0, pvy, py0, _, _ = segments[idx - 1]
                ox, oy = px0 + pvx * t, py0 + pvy * t
                if abs(ox - bx) > 0.5 * fw or abs(oy - by) > 0.9 * fh:
                    old = Candidate(float(ox), float(oy), fw, fh, 0.55,
                                    "trajectory-predicted", "suspected", target,
                                    "跳段确认前旧轨迹预测位（双框）")
                    old.sources = [old.source]
                    cands.append(old)
                    main.status = "suspected"
                    status = "suspected"
            if max_boxes > 1:
                for c in results[t]["candidates"]:
                    if c.score >= 0.72 and len(cands) < max_boxes and abs(c.x - bx) > 0.6 * fw:
                        cands.append(c)
            results[t]["candidates"] = cands
            results[t]["status"] = status
    return results


def _run_indices(rec, args, box, indices, t0=None):
    """一遍逐帧识别+轨迹后处理。indices=None 全视频顺序；
    给定帧号可递减（修正向过去反向识别，锚帧在首位）。"""
    results, all_cands, cuts = [], [], []
    t0 = t0 or time.time()
    source = iter_frames(args.input, args.max_frames, args.stride) \
        if indices is None else iter_indices(args.input, indices)
    for idx, frame, fps in source:
        while args.pause_file and os.path.exists(args.pause_file):
            time.sleep(0.05)
        try:
            status, cands = rec.recognize_frame(frame)
        except Exception:
            import traceback; traceback.print_exc()
            safe_print(f"[警告] 第{idx}帧识别异常，按上一帧位置框住继续", flush=True)
            bx, by = (rec.prev_box[0], rec.prev_box[1]) if rec.prev_box else (rec.fx, rec.fy)
            c = Candidate(float(bx), float(by), rec.fw, rec.fh, 0.30,
                          "prev-predicted", "suspected", rec.target, "本帧异常，请检查")
            c.sources = [c.source]
            status, cands = "suspected", [c]
        all_cands.append(list(rec.last_candidates))
        cuts.append(bool(rec.last_cut))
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
        safe_print(f"帧 {idx}: {status} 候选 {len(cands)} "
              f"最高分 {cands[0].score if cands else 0}", flush=True)
        if indices is None and args.out and len(results) % 10 == 0:
            _write_results(args, box, results, rec, t0)
    for r in results:
        r["candidates"] = [Candidate(c["x"], c["y"], c["w"], c["h"], c["score"],
                                     c["source"], c["status"], c["matched_text"],
                                     c["detail"]) for c in r["candidates"]]
        for c in r["candidates"]:
            c.sources = [c.source]
    for i, r in enumerate(results):
        src_map = {(round(c.x,1), round(c.y,1)): c.sources for c in all_cands[i]} if i < len(all_cands) else {}
        for c in r["candidates"]:
            c.sources = src_map.get((round(c.x,1), round(c.y,1)), [c.source])
    results = refine_trajectory(results, all_cands, cuts, box, args.text, args.max_boxes)
    for r in results:
        r["candidates"] = [{**asdict(c),
                            "x": round(float(c.x), 1), "y": round(float(c.y), 1),
                            "w": round(float(c.w), 1), "h": round(float(c.h), 1),
                            "score": round(float(c.score), 4)}
                           for c in r["candidates"]]
    return results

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
    ap.add_argument("--det-limit", type=int, default=960)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--first-frame-ocr", action="store_true", help="只识别首帧框内文字")
    ap.add_argument("--technique", choices=("hybrid", "template", "ocr"),
                    default="template", help="识别技术（默认纯模板，混合第二，纯OCR第三）")
    ap.add_argument("--ocr-passes", type=int, choices=(0, 1, 2, 3, 4, 5), default=0,
                    help="OCR遍数1-5：1原图 2+CLAHE 3+反色 4+v5原图 5+v5增强")
    ap.add_argument("--serve", action="store_true", help="常驻预热服务（首帧读字）")
    ap.add_argument("--max-boxes", type=int, choices=(1,2,3,4,5), default=1, help="每帧最多框数")
    ap.add_argument("--pause-file", default="", help="存在时暂停识别")
    ap.add_argument("--spot-check-every", type=int, default=30,
                    help="混合模式OCR抽查间隔帧数，0=不抽查")
    ap.add_argument("--frame-start", type=int, default=-1,
                    help="修正重识别起始帧（含），-1=全视频")
    ap.add_argument("--frame-end", type=int, default=-1,
                    help="修正重识别结束帧（含）")
    ap.add_argument("--anchor-frame", type=int, default=-1,
                    help="修正锚帧：--box 是该帧用户修正框，模板取该帧")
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
    range_mode = args.frame_start >= 0 and args.frame_end >= args.frame_start \
        and args.anchor_frame >= 0
    if range_mode:
        first = get_frame_at(args.input, args.anchor_frame)
        if first is None:
            raise SystemExit(f"读不到修正锚帧 {args.anchor_frame}")
    else:
        frames = list(iter_frames(args.input, max_frames=1))
        if not frames:
            raise SystemExit("输入里没有可读的帧")
        first = imread_unicode(args.first_frame) if args.first_frame else frames[0][1]

    if args.first_frame_ocr:
        eng = load_rec_engine(args.models_dir)
        txt, conf = ocr_crop_text(eng, first, box)
        payload = {"first_frame_text": txt, "score": conf}
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
        safe_print(json.dumps(payload, ensure_ascii=False))
        return 0
    rec = Recognizer(args.text or "?", box, first, models=models,
                     use_v5=not args.no_v5,
                     ocr_variants=tuple(args.ocr_variants.split(",")),
                     det_limit=args.det_limit,
                     technique=args.technique, ocr_passes=args.ocr_passes,
                     spot_check_every=args.spot_check_every, max_boxes=args.max_boxes)
    if not args.text and args.technique != "template":
        raise SystemExit("需要 --text 目标水印文字（或先用 --first-frame-ocr 识别）")
    # 纯模板不填文字也能开始：靠框选像素模板跟踪，字形模板自动跳过

    t0 = time.time()
    if range_mode:
        # 开始修正 = 开始识别，只限范围：锚帧修正框为模板/种子，
        # 向未来一遍、向过去反向一遍（锚帧都含），轨迹后处理同全量
        lo, hi, anchor = args.frame_start, args.frame_end, args.anchor_frame
        # 锚帧可在 AB 区间外：从锚帧跟踪进来，只保留区间内结果
        results = []
        if anchor <= hi:
            fwd = _run_indices(rec, args, box, list(range(anchor, hi + 1)))
            results.extend(r for r in fwd if lo <= r["frame"] <= hi)
        if lo < anchor:
            rec.reset_state()
            bwd = _run_indices(rec, args, box, list(range(anchor, lo - 1, -1)))
            results.extend(r for r in bwd if lo <= r["frame"] <= hi and r["frame"] != anchor)
        results.sort(key=lambda r: r["frame"])
        for r in results:
            if r["frame"] == anchor:
                r["status"] = "normal"
                r["candidates"] = [{**asdict(Candidate(
                    float(box[0]), float(box[1]), float(box[2]), float(box[3]),
                    1.0, "manual-corrected", "normal", args.text,
                    "用户修正框")), "x": round(float(box[0]), 1),
                    "y": round(float(box[1]), 1), "w": round(float(box[2]), 1),
                    "h": round(float(box[3]), 1), "score": 1.0}]
    else:
        results = _run_indices(rec, args, box, None, t0=t0)
    summary = _summary(results, rec, t0, args)
    out = {"target_text": args.text, "first_box": box, "summary": summary,
           "frames": results}
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
        safe_print(f"已写 {args.out}")
    safe_print(json.dumps(summary, ensure_ascii=False))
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
