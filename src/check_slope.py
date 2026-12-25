"""原理检验三：亮暗变化和检出率是不是由坑壁坡度决定。

一、用照片的光照背景，算不同坡度会带来多大的亮度变化，看正比关系在哪里失效；
二、量板面噪声随观察范围怎样变化；
三、把 limits.py 的检出率分别按坡度、按深度排，看哪一种能把不同宽度的坑合到一条曲线上。
旧照片训练时用过，成绩偏高，所以“查出一半要多陡”以只看没见过的照片为准。
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize

from frames import FRAMES, Frame, blur
from measure import EFFECTIVE_MM
from physics import contrast_and_slope

SLOPES = (1, 2, 3, 5, 7, 10, 14, 20, 30, 50, 70, 100, 140, 200, 300)  # mrad
SAMPLES = 4000


def sample(field, y, x):
    return ndi.map_coordinates(field, [y, x], order=1)


def brightness(frame, rng):
    """随机位置、随机方向错开一段后，变化最大的那种颜色变了多少（中位数），以及按正比外推的值。"""
    clear = frame.lit.all(0) & (frame.to_edge >= 3)
    spots = np.argwhere(clear)
    y, x = spots[rng.choice(len(spots), SAMPLES)].T.astype(float)
    angle = rng.uniform(0, 2 * np.pi, SAMPLES)
    log = np.log(np.maximum(frame.field, 0.5))
    gx, gy = (np.stack([ndi.sobel(a, axis) / 8 for a in log]) for axis in (1, 0))
    rows = []
    for slope in SLOPES:
        u = EFFECTIVE_MM * slope / 1000 / frame.cell_mm
        yy, xx = y + u * np.sin(angle), x + u * np.cos(angle)
        ok = (yy > 0) & (xx > 0) & (yy < frame.h - 1) & (xx < frame.w - 1)
        ok[ok] &= clear[yy[ok].round().astype(int), xx[ok].round().astype(int)]
        seen = [np.abs(sample(f, yy[ok], xx[ok]) / sample(f, y[ok], x[ok]) - 1) for f in frame.field]
        line = [np.abs(u * (sample(a, y[ok], x[ok]) * np.cos(angle[ok]) + sample(b, y[ok], x[ok]) * np.sin(angle[ok])))
                for a, b in zip(gx, gy)]
        rows.append([slope, round(float(np.median(np.max(seen, 0))), 4), round(float(np.median(np.max(line, 0))), 4), int(ok.sum())])
    return rows


def plate_noise(frame, name):
    """没有坑的地方，明暗变化在不同观察范围下的起伏。"""
    r, _ = contrast_and_slope(frame, frame.light)
    clear = frame.lit.all(0) & (frame.to_edge >= 8)
    for pit in FRAMES[name]["pits"]:
        x, y = frame.to_cell(pit)
        clear &= np.hypot(frame.gx - x, frame.gy - y) > 14
    rows = []
    for size in (0.8, 1.25, 2, 3.2, 5):
        band = np.stack([blur(a, size) - blur(a, 2.5 * size) for a in r])
        rows.append([round(2.355 * size * frame.cell_mm, 1), round(float(np.sqrt(np.mean(band[:, clear] ** 2))), 4)])
    return rows


def curve(x, hit, total):
    """用一条 S 形曲线拟合全部宽度的检出率。返回查出一半、查出八成的位置，以及拟合得有多差（越小越好）。"""
    def miss(p):
        rate = np.clip(1 / (1 + np.exp(-p[1] * (np.log(x) - p[0]))), 1e-9, 1 - 1e-9)
        return -np.sum(hit * np.log(rate) + (total - hit) * np.log(1 - rate))

    rate = np.clip(hit / total, 1e-12, 1 - 1e-12)
    perfect = -np.sum(hit * np.log(rate) + (total - hit) * np.log(1 - rate))
    best = min((minimize(miss, [np.log(np.median(x)), k], method="Nelder-Mead") for k in (1, 3, 5)), key=lambda r: r.fun)
    return np.exp(best.x[0]), np.exp(best.x[0] + np.log(4) / best.x[1]), best.x[1], 2 * (best.fun - perfect)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data")
    parser.add_argument("--limits", default="results/limits", help="limits.py 的结果")
    parser.add_argument("--out", default="results/principle")
    args = parser.parse_args()
    out, rng, table, noise = Path(args.out), np.random.default_rng(0), [], []
    out.mkdir(parents=True, exist_ok=True)
    for name in ("steel_a", "steel_b"):
        frame = Frame.load(name, args.data)
        table += [[name, *row] for row in brightness(frame, rng)]
        noise += [[name, *row] for row in plate_noise(frame, name)]
        print(name, "每 1 mrad 的亮度变化", f"{table[-len(SLOPES)][2]:.2%}", "；噪声", noise[-5:])
    counts = {}
    for path in sorted(Path(args.limits).glob("*.csv")):
        for r in csv.DictReader(open(path, encoding="utf-8-sig")):
            for who in (r["照片"], "全部"):
                c = counts.setdefault(who, {}).setdefault((float(r["宽度_mm"]), float(r["深度_mm"])), [0, 0])
                c[0] += int(r["报警数"])
                c[1] += int(r["总数"])
    for who, words in (("steel_b", "只看没见过的照片"), ("全部", "全部照片合起来")):  # 最后一轮的“全部”写进 detection_by_slope.csv
        if who not in counts:
            continue
        width, depth = np.array(sorted(counts[who])).T
        hit, total = np.array([counts[who][k] for k in sorted(counts[who])]).T
        slope = 1000 * np.exp(-0.5) * depth / (width / 2.355)  # 高斯形坑最陡处的坡度，mrad
        for label, x, unit in (("按坡度", slope, "mrad"), ("按深度", depth, "mm")):
            half, most, _, bad = curve(x, hit, total)
            print(f"{words}，{label}排：查出一半 {half:.3g} {unit}，查出八成 {most:.3g} {unit}，拟合偏差 {bad:.0f}")
    for name, head, rows in (("brightness_by_slope.csv", ["照片", "坡度_mrad", "亮度变化", "按正比外推", "取样数"], table),
                             ("plate_noise.csv", ["照片", "观察范围_mm", "噪声"], noise),
                             ("detection_by_slope.csv", ["宽度_mm", "深度_mm", "坡度_mrad", "查出", "总数"],
                              [[w, d, round(s, 1), h, n] for w, d, s, h, n in zip(width, depth, slope, hit, total)])):
        with open(out / name, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(head)
            writer.writerows(rows)


if __name__ == "__main__":
    main()
