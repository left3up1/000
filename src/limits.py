"""仿真：往真实照片里放已知宽度和深度的坑，看新 AI 能报警多少。先跑 train.py 和 evaluate.py。

坑是按训练时同样的物理规律造的，结果会偏乐观，只用来指导做多大、多深的样本。
steel_a 是训练用过的照片，成绩更偏高，不要和 steel_b 的合在一起报。
"""
import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

from evaluate import load_models
from frames import CELL_MM, FRAMES, Frame, blur
from measure import EFFECTIVE_MM
from physics import dent_shift, features, relight
from train import GUARD, score_map

DEPTHS = [0.02, 0.04, 0.06, 0.09, 0.13]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data")
    parser.add_argument("--work", default="work")
    parser.add_argument("--out", default="results")
    parser.add_argument("--frame", choices=["steel_a", "steel_b"], default="steel_b")
    parser.add_argument("--width", type=float, default=10, help="坑的半高宽，mm")
    parser.add_argument("--depths", type=float, nargs="+", default=DEPTHS, help="坑的深度，mm")
    parser.add_argument("--name", default="limits", help="结果放进 results/ 下的哪个文件夹")
    parser.add_argument("--distance", type=float, default=EFFECTIVE_MM, help="改用别的等效距离（mm）；按镜头焦距反推是 394")
    args = parser.parse_args()
    alarm = json.loads((Path(args.out) / "alarm.json").read_text(encoding="utf-8"))["alarm"]
    models = [m for _, m in load_models(args.work, "rgb")][:4]
    frame, rng = Frame.load(args.frame, args.data), np.random.default_rng(5)
    pits = np.array([frame.to_cell(p) for p in FRAMES[args.frame]["pits"]])
    spots = np.argwhere(frame.usable & (frame.to_edge >= 6))
    size, rows = args.width / 2.355 / CELL_MM, []
    for depth in args.depths:
        reach = depth / (size * CELL_MM) / np.exp(0.5) * args.distance / CELL_MM
        hit = total = 0
        for _ in range(3):
            shift, placed = np.zeros((2, frame.h, frame.w), np.float32), []
            for _ in range(400):
                if len(placed) >= 14:
                    break
                cy, cx = spots[rng.integers(len(spots))]
                if any(np.hypot(cx - x, cy - y) < 7 * size + 4 for x, y in placed):
                    continue
                if np.hypot(*(np.array([cx, cy]) - pits).T).min() < GUARD + 3 * size:
                    continue
                one = dent_shift(frame, cx, cy, size, reach)
                shift[0] += one[0]
                shift[1] += one[1]
                placed.append((cx, cy))
            x = features(frame, np.where(frame.lit, relight(frame, frame.light, shift), 0))
            heat = blur(np.mean([score_map(m, x, frame.usable) for m in models], 0), 0.8)
            for cx, cy in placed:
                total += 1
                hit += bool(heat[max(0, cy - 3):cy + 4, max(0, cx - 3):cx + 4].max() >= alarm)
        rows.append([args.frame, args.width, depth, hit, total])
        print(f"{args.frame} 宽 {args.width:g} mm 深 {depth:.2f} mm：报警 {hit}/{total}", flush=True)
    path = Path(args.out) / args.name / f"{args.frame}_{args.width:g}mm.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["照片", "宽度_mm", "深度_mm", "报警数", "总数"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
