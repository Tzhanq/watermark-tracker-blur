#!/usr/bin/env python3
"""逐帧核对跟踪报告与真值：跟上帧数/总帧数、最大/平均误差、不确定帧数。
跟上定义：有框且中心误差 <= 6px。用法：verify_report.py <case.truth.json> <report.json>
"""
import json, math, sys

truth = json.load(open(sys.argv[1]))
report = json.load(open(sys.argv[2]))
tframes = {f["index"]: f for f in truth["frames"]}
tracked = uncertain = wrong = 0
errors = []
wrong_list = []
for f in report["frames"]:
    t = tframes[f["index"]]
    if f["box"] is None:
        uncertain += 1
        continue
    cx = f["box"]["x"] + f["box"]["w"] / 2
    cy = f["box"]["y"] + f["box"]["h"] / 2
    tcx = t["x"] + t["w"] / 2
    tcy = t["y"] + t["h"] / 2
    err = math.hypot(cx - tcx, cy - tcy)
    errors.append(err)
    if err <= 6.0:
        tracked += 1
    else:
        wrong += 1
        wrong_list.append((f["index"], round(err, 1), f["mode"]))
total = len(report["frames"])
print(f"{truth['case']}: 跟上 {tracked}/{total}，不确定 {uncertain}，跟错 {wrong}，"
      f"最大误差 {max(errors) if errors else -1:.1f}px，平均误差 {sum(errors)/len(errors) if errors else -1:.2f}px，"
      f"重搜 {report['relocalized_frames']} 帧，回补 {report['backfilled_frames']} 帧")
if wrong_list:
    print("  跟错帧（帧号,误差px,模式）:", wrong_list[:20])
