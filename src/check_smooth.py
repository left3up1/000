"""原理检验七：坑外的光照平不平滑。平滑，才能从坑外推出坑里原来的光照，变亮方向才算得准。

在公开的金属板上（见 plates.py direction），坑外的亮度变化能用平滑曲面解释 95% 以上时，方向基本都算得准；做不到时差得多。
这里用同一个程序量我们自己的三张照片：随机位置里有多少满足这个条件，真坑的方向又差多少。只看照片，不需要训练。
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from check_direction import HOLE, load
from frames import FRAMES
from plates import SMOOTH, one_direction

WINDOW = 70       # 取坑周围多大一块，单位是同色像素
PLACES = 250      # 每张照片取几个随机位置


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="results/principle")
    args = parser.parse_args()
    rows = []
    for name, info in FRAMES.items():
        planes, clipped, plate = load(name, args.data)
        yy, xx = np.mgrid[:planes[0].shape[0], :planes[0].shape[1]]
        logs = [np.log(ndi.gaussian_filter(p, 1.0) + 2) for p in planes]
        bad = [ndi.binary_dilation(c, iterations=2) | ~plate | (p <= 4) for c, p in zip(clipped, planes)]

        def look(cx, cy):
            window = np.s_[int(cy - WINDOW):int(cy + WINDOW) + 1, int(cx - WINDOW):int(cx + WINDOW) + 1]
            mask = np.hypot(xx[window] - cx, yy[window] - cy) < HOLE
            return [one_direction(log[window], b[window], np.zeros_like(mask), mask) for log, b in zip(logs, bad)]

        pits = [(x / 2, y / 2) for x, y in info["pits"]]
        places = [(f"{i} 号坑", *p) for i, p in enumerate(pits, 1)]
        ys, xs = np.where(ndi.binary_erosion(plate, iterations=WINDOW - 10))
        for j in np.random.default_rng(0).integers(len(ys), size=PLACES):
            if all(np.hypot(xs[j] - x, ys[j] - y) > 90 for x, y in pits):
                places.append(("没有坑", xs[j], ys[j]))
        for label, cx, cy in places:
            for colour, found in zip("红绿蓝", look(cx, cy)):
                if found:
                    rows.append([name, label, colour, round(2 * cx), round(2 * cy), round(float(found[2]), 1), round(float(found[3]), 3)])
        away, pit = ([r for r in rows if r[0] == name and (r[1] == "没有坑") == empty] for empty in (True, False))
        text = f"{name}：随机位置 {len(away)} 次，坑外光照平滑程度 {SMOOTH:.0%} 以上的占 {np.mean([r[6] >= SMOOTH for r in away]):.0%}"
        if pit:
            gap = np.abs([r[5] for r in pit])
            text += f"；真坑 {len(pit)} 个方向，平均差 {gap.mean():.0f} 度，{(gap <= 30).sum()} 个在 30 度以内"
        print(text)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "smooth.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["照片", "位置", "颜色", "原图x", "原图y", "方向偏差_度", "坑外光照平滑程度"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
