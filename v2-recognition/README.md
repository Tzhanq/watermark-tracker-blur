# v2 识别原型

每帧独立全图识别，宁可错杀不可放过；不依赖上一帧位置（跳变当帧定位）；
模板只来自首帧用户框，识别过程不学习，防跟错后自我强化。

## 管线（候选全部保留，合并去重，不同位置都留）

1. **PP-OCRv6 medium**（主力）：原图 / CLAHE 对比度 / 反色三版本各跑检测+识别
2. **PP-OCRv5_server**（复核）：原图 / CLAHE 两版本
3. **首帧模板匹配**：整串 / 整字 / 偏旁子块（左/右/上/下/四象限），
   灰度 + 高通两版，尺度 0.85/1.0/1.18；单字或子块命中即按字格几何反推整串框
4. OCR 文字比对：整串相等 / 子串（只读出几字）/ 单字 / 偏旁映射 / 形近字，
   重复字多义时多假设全保留；文字对不上但尺寸像水印的框作疑似误报保留
5. 合并：同位置（IoU>0.45 或中心距小）合并并累积来源，多层互证加分；
   不同位置候选全部保留（上限 12）
6. 状态：有 normal 候选=normal；只有低分候选=suspected（橙）；
   无候选=unrecognized（红，异常列表）

增强版本（enhance_variants）：original / inverted / clahe / stretch / highpass。
白字灰底、白字近白底靠反色+CLAHE+高通救；模板层高通版对半透明更稳。

## 模型

见 `models/README.md`（RapidOCR ModelScope 官方仓库 v3.10.0，SHA256 已校验，
四模型合计 311,445,228 字节）。模型路径可配置：`--models-dir` 或
`Recognizer(models={...})`；缺模型时该层自动跳过并打印警告。

依赖：rapidocr 3.10.1（新装入 .venv；旧 rapidocr-onnxruntime 1.4.4 仍在，
但其 PP-OCRv4 mobile 模型不参与 v2 管线）、onnxruntime、opencv、pillow、numpy。

## 用法

```bash
.venv/bin/python recognize.py --input 首帧.png --box x,y,w,h --first-frame-ocr
.venv/bin/python recognize.py --input 视频.mp4 --text 青青草原 --box x,y,w,h --out result.json
.venv/bin/python recognize.py --input 帧目录/ --text 青青草原 --box x,y,w,h --out result.json
# 可选：--no-v5 --ocr-variants original,clahe,inverted --det-limit 960 --stride 1 --max-frames 0
```

输出 JSON：`summary{total,normal,suspected,unrecognized,elapsed_sec}` +
每帧 `{frame,time_sec,status,candidates[{x,y,w,h,score,source,sources,status,matched_text,detail}]}`。

## 合成验证

`test_synthetic.py`：640×360、文字「青青草原」、每场景 6 帧，命中标准为
任一候选与真值框 IoU≥0.35。2026-12-24 实测（日志 `synthetic_final.log`）：

| 场景 | 命中 | 平均误报候选/帧 |
|---|---|---|
| 移动 | 6/6 | 1.17 |
| 瞬间跳变 | 6/6 | 0.83 |
| 低对比白字灰底 | 6/6 | 1.0 |
| 半透明 0.35/0.2 | 6/6 | 1.17 |
| 遮挡只剩偏旁（草的艹） | 5/6 | 10.17 |

首帧 OCR 实测读出「青青草原」conf=1.000。遮挡场景误报明显偏多，是当前短板：
子块模板在忙碌背景上噪声大，靠「OCR 高分命中时压制远处低分候选」只能救
非遮挡帧；遮挡帧 OCR 没把握时模板候选全保留，误报随之放大。

## 已知短板（未验证/待真实视频）

- 本 VM 只有 1.5 CPU，合成帧约 30 秒/帧量级；真实机器速度未测，
  792 帧视频全量耗时需在用户机器上实测，必要时调 det-limit/版本数。
- 偏旁映射表只覆盖常见字；表外字靠模板子块层。
- 合成背景与真实视频压缩噪声/复杂画面不同，真实样本逐帧验证未做（等原视频）。
- 旋转水印、竖排文字未处理；尺度只覆盖 0.85–1.18 倍。
- 误报候选数偏多（宁可错杀取向），靠预览里删框/删所有误报处理。
