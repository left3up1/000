"""原理检验八：2 号坑的变亮方向为什么偏差大，是不是因为它不圆。只看照片，不需要训练。

坑的长短和朝向在一张照片里拟合，再拿去预测另一张照片里的方向，所以检验时没有用到被检验的那张。
理论方向的算法和 check_direction.py 相同，只是把坑画成拟合出的形状，再用同一套办法量一遍。
"""
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy import ndimage as ndi

from check_direction import HOLE, directions
from check_third_colour import HALF, cubic, cut, fit, load, shift
from frames import FRAMES

STEEL = ("steel_a", "steel_b")
WIDE, FAR = 130, 75  # 画坑的窗口、量背景的最远距离，单位是同色像素


def plate_angle(name):
    """钢板在画面里转了多少弧度。"""
    a, b = (complex(*c) for c in FRAMES[name]["corners"])
    return np.angle(b - a)


def shape(job):
    folder, name, index = job
    x, y, logs, good = cut(*load(name, folder, 6), FRAMES[name]["pits"][index])
    return fit(x, y, logs, good, [c for c in range(3) if good[c].sum() > 800])


def painted(folder, name, xy, p):
    """把形状为 p 的坑画进照片自己的光照背景，再按 check_direction.py 的办法量方向。"""
    planes, clipped, plate = load(name, folder, 8)
    cx, cy = xy[0] / 2, xy[1] / 2
    x0, y0 = int(cx) - WIDE, int(cy) - WIDE
    window = np.s_[max(0, y0):min(planes[0].shape[0], y0 + 2 * WIDE), max(0, x0):min(planes[0].shape[1], x0 + 2 * WIDE)]
    y, x = np.mgrid[window].astype(float)
    x, y = x - cx, y - cy
    r, drawn = np.hypot(x, y), []
    for plane, clip in zip(planes, clipped):
        ok = (plate & ~clip)[window] & (r >= HOLE) & (r < FAR) & (plane[window] > 4)
        k = np.linalg.lstsq(cubic(x[ok] / HALF, y[ok] / HALF), np.log(ndi.gaussian_filter(plane[window], 1.0)[ok]), rcond=None)[0]
        ux, uy = shift(p, x, y)
        whole = plane.copy()
        whole[window] = np.where(r < FAR, np.exp(cubic((x + ux) / HALF, (y + uy) / HALF) @ k), plane[window])
        drawn.append(whole)
    return [d[1] for d in directions(drawn, clipped, plate, xy)]


def compare(job):
    """返回一个坑在一张照片里的偏差：当成圆坑，和用另一张照片拟合出的形状。"""
    folder, name, index, other, p = job
    xy = FRAMES[name]["pits"][index]
    seen = [d[1] for d in directions(*load(name, folder, 8), xy)]
    p = p.copy()
    p[:2] = 0
    p[5] += plate_angle(name) - plate_angle(other)
    round_one = p.copy()
    round_one[4] = 0
    return [[(s - t + 180) % 360 - 180 for s, t in zip(seen, painted(folder, name, xy, q))] for q in (round_one, p)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="results/principle")
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    args = parser.parse_args()
    keys, rows = [(n, i) for i in range(3) for n in STEEL], []
    with ProcessPoolExecutor(args.jobs) as pool:
        shapes = dict(zip(keys, pool.map(shape, [(args.data, n, i) for n, i in keys])))
        other = {STEEL[0]: STEEL[1], STEEL[1]: STEEL[0]}
        errors = dict(zip(keys, pool.map(compare, [(args.data, n, i, other[n], shapes[other[n], i]) for n, i in keys])))
    for n, i in keys:
        p = shapes[n, i]
        long = (np.degrees(p[5]) + (90 if p[4] > 0 else 0)) % 180
        rows.append([n, i + 1, round(float(np.exp(2 * abs(p[4]))), 2), round(float(long)), *(round(float(v)) for e in errors[n, i] for v in e)])
        print(f"{n} {i + 1} 号坑：长宽比 {rows[-1][2]}，长轴朝 {rows[-1][3]} 度；偏差 当圆坑算 {rows[-1][4:7]}，用另一张照片的形状算 {rows[-1][7:]}")
    for i in range(3):
        mine = np.abs([r[4:] for r in rows if r[1] == i + 1])
        print(f"{i + 1} 号坑平均偏差：当圆坑算 {mine[:, :3].mean():.0f} 度，算上形状 {mine[:, 3:].mean():.0f} 度")
    path = Path(args.out) / "shape.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["照片", "真坑", "长宽比", "长轴方向_度", *(f"{w}_{c}偏差_度" for w in ("当圆坑", "算上形状") for c in "RGB")])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
