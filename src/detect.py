"""找坑：粗网格查宽而浅的坑，细网格查 1～3 mm 的小坑，列出位置、把握、估算的宽度和深度。

先跑 train.py 和 evaluate.py；要查小坑，再跑 train_fine.py 和 evaluate_fine.py。

已登记的照片：python src/detect.py --data data --frame aluminium
新照片：python src/detect.py --raw 新图.raw --bits 12 --outline "600,1000 2500,1000 2500,2900 600,2900"
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import fine
from evaluate import load_models
from evaluate_fine import load_models as load_fine_models
from frames import FINE, FRAMES, HEIGHT, WIDTH, Frame, find_file, read_raw
from measure import measure
from physics import features
from train import CHANNELS, candidates, score_map


def small_ones(path, bits, outline, size, work, out, top):
    """细网格的候选：(原图x, 原图y, 把握)，从高到低，以及细网格的报警线。"""
    line = json.loads((out / "alarm_fine.json").read_text(encoding="utf-8"))["alarm"]
    frame = Frame(path, bits, outline, size, cell=FINE)
    points, _, x = fine.scan(frame, frame.light)
    score = np.mean([m.predict_proba(x)[:, 1] for m in load_fine_models(work)["whole"]], 0)
    order = np.argsort(-score)
    keep = [i for n, i in enumerate(order) if n < top or score[i] >= line]
    return [(*frame.to_raw(*points[i]), float(score[i])) for i in keep], line


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data")
    parser.add_argument("--work", default="work")
    parser.add_argument("--out", default="results")
    parser.add_argument("--frame", choices=list(FRAMES))
    parser.add_argument("--raw", help="新的原始图")
    parser.add_argument("--bits", type=int, choices=[8, 12], default=12)
    parser.add_argument("--outline", help='钢板轮廓的顶点，原图像素，例如 "600,1000 2500,1000 2500,2900 600,2900"')
    parser.add_argument("--top", type=int, default=10, help="至少列出几个候选")
    args = parser.parse_args()
    if args.frame:
        info = FRAMES[args.frame]
        path, bits, outline, size, name = find_file(args.data, info["file"]), info["bits"], info["outline"], info["size"], args.frame
    elif args.raw and args.outline:
        path, bits, size, name = args.raw, args.bits, (WIDTH, HEIGHT), Path(args.raw).stem
        outline = [tuple(float(v) for v in p.split(",")) for p in args.outline.split()]
    else:
        parser.error("请给 --frame，或者同时给 --raw 和 --outline")
    models = load_models(args.work, "rgb")
    if not models:
        parser.error("work/ 里没有模型，先跑 python src/train.py")
    alarm_file = Path(args.out) / "alarm.json"
    alarm = json.loads(alarm_file.read_text(encoding="utf-8"))["alarm"] if alarm_file.exists() else 0.84
    frame = Frame(path, bits, outline, size)
    x = features(frame, frame.light, CHANNELS["rgb"])
    heat = np.mean([score_map(m, x, frame.usable) for _, m in models], 0)
    planes, clipped = read_raw(path, bits)
    rows = []
    for i, (px, py, score) in enumerate(candidates(frame, heat, frame.usable), 1):
        if i > args.top and score < alarm:
            break
        m = measure(planes, clipped, (px, py)) if score >= alarm else dict(steady=False)  # 只量报警的，每个约几秒
        rows.append(["宽而浅", i, round(px), round(py), round(score, 2), "是" if score >= alarm else "",
                     round(m["width"], 1) if m["steady"] else "", round(m["depth"], 2) if m["steady"] else ""])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    line = None
    if (Path(args.work) / "fine" / "models.pkl").exists() and (out / "alarm_fine.json").exists():
        small, line = small_ones(path, bits, outline, size, args.work, out, args.top)
        rows += [["小坑", i, round(px), round(py), round(s, 2), "是" if s >= line else "", "", ""] for i, (px, py, s) in enumerate(small, 1)]
    head = ["类别", "排名", "x", "y", "分数", "报警", "估算宽度_mm", "估算深度_mm"]
    with open(out / f"candidates_{name}.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(head)
        writer.writerows(rows)
    print("\t".join(head))
    for row in rows:
        print("\t".join(str(v) for v in row))
    print(f"报警线：宽而浅的坑 {alarm}，小坑 {line if line else '没有训练'}。照明够亮、能判断的区域约 {frame.usable.sum() * (8 * 25 / 183.3) ** 2 / 100:.0f} 平方厘米。宽度和深度只对报警的候选估算，估不准的留空。")


if __name__ == "__main__":
    main()
