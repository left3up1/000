"""原理检验二：三种颜色是不是共用一个错位场。只看照片，不需要训练。

只用两种颜色拟合出坑的错位场，再算第三种颜色在坑里该怎么变，和实际比较。
第三种颜色在坑内的像素完全不参与拟合。对照是没有坑的随机位置。
"""
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares

from check_direction import SUSPECTS, load
from frames import FRAMES, MM_PER_PX, Frame
from measure import EFFECTIVE_MM

HALF = 56      # 取多大的窗口，单位是同色像素
CONTROLS = 24  # 每张钢板照片取几个无坑位置
load = lru_cache(None)(load)


def cubic(x, y):
    """光照背景用三次曲面表示。"""
    return np.stack([x ** i * y ** j for i in range(4) for j in range(4 - i)], -1)


def cut(planes, clipped, plate, xy):
    """取出位置周围的窗口：坐标、三种颜色的对数亮度、可用的像素。"""
    cx, cy = xy[0] / 2, xy[1] / 2
    x0, y0 = int(round(cx)), int(round(cy))
    rows, cols = planes[0].shape
    window = np.s_[max(0, y0 - HALF):min(rows, y0 + HALF + 1), max(0, x0 - HALF):min(cols, x0 + HALF + 1)]
    ys, xs = np.mgrid[window]
    logs, good = [], []
    for plane, clip in zip(planes, clipped):
        ok = (plate & ~ndi.binary_dilation(clip, iterations=2))[window]
        weight = ndi.gaussian_filter(ok.astype(np.float32), 1.5)
        smooth = ndi.gaussian_filter(np.where(ok, plane[window], 0), 1.5) / np.maximum(weight, 1e-3)
        logs.append(np.log(np.maximum(smooth, 1))[::2, ::2])
        good.append(((weight > 0.98) & (smooth > 4))[::2, ::2])
    return xs[::2, ::2] - cx, ys[::2, ::2] - cy, logs, good


def shift(p, x, y):
    """椭圆形坑的错位场。p：中心 x、中心 y、高斯半径、最大错位、拉长程度、方向。"""
    px, py, size, reach, stretch, angle = p
    dx, dy, c, s, r = x - px, y - py, np.cos(angle), np.sin(angle), np.exp(stretch)
    a, b = (dx * c + dy * s) * r, (-dx * s + dy * c) / r
    e = reach / size * np.exp(0.5 - (a * a + b * b) / 2 / size ** 2)
    ga, gb = a * r * e, b / r * e
    return -(ga * c - gb * s), -(ga * s + gb * c)


def fit(x, y, logs, good, colours):
    """只用 colours 里的颜色拟合坑的形状。"""
    def misfit(p, noise):
        ux, uy = shift(p, x, y) if p is not None else (0, 0)
        terms, out = cubic((x + ux) / HALF, (y + uy) / HALF), []
        for c in colours:
            k = np.linalg.lstsq(terms[good[c]], logs[c][good[c]], rcond=None)[0]
            out.append((logs[c][good[c]] - terms[good[c]] @ k) / noise[c])
        return out

    noise = [1.0] * 3
    for c, d in zip(colours, misfit(None, noise)):
        noise[c] = max(0.004, 1.4826 * float(np.median(np.abs(d - np.median(d)))))
    best = None
    for reach in (25.0, -25.0):
        for size in (9.0, 16.0):
            found = least_squares(lambda p: np.concatenate(misfit(p, noise)), [0, 0, size, reach, 0, 0], loss="soft_l1", max_nfev=40,
                                  bounds=([-14, -14, 4, -120, -0.6, -3.2], [14, 14, 32, 120, 0.6, 3.2]))
            if best is None or found.cost < best.cost:
                best = found
    return best.x


def compare(x, y, log, good, p):
    """留出的那种颜色：背景只用坑外的像素定，返回坑内预测和实测的相关系数、实测是预测的几倍。"""
    ux, uy = shift(p, x, y)
    edge, r = min(2.2 * p[2], 38), np.hypot(x - p[0], y - p[1])
    inside, ring = (r < edge) & good, (r >= edge) & good
    if inside.sum() < 150 or ring.sum() < 250:
        return None
    k = np.linalg.lstsq(cubic(x[ring] / HALF, y[ring] / HALF), log[ring], rcond=None)[0]
    back = cubic(x / HALF, y / HALF) @ k
    told = (cubic((x + ux) / HALF, (y + uy) / HALF) @ k - back)[inside]
    seen = (log - back)[inside]
    a, b = told - told.mean(), seen - seen.mean()
    return float((a * b).sum() / np.sqrt((a ** 2).sum() * (b ** 2).sum() + 1e-12)), float((a * b).sum() / (a ** 2).sum())


def examine(job):
    folder, name, label, xy = job
    x, y, logs, good = cut(*load(name, folder, 6), xy)
    rows = []
    for c in range(3):
        others = [k for k in range(3) if k != c and good[k].sum() > 800]
        if len(others) < 2:
            continue
        p = fit(x, y, logs, good, others)
        found = compare(x, y, logs[c], good[c], p)
        if found:
            size = 2 * p[2] * MM_PER_PX
            depth = 2 * p[3] * MM_PER_PX / EFFECTIVE_MM * size * np.exp(0.5)
            rows.append([name, label, "RGB"[c], round(found[0], 2), round(found[1], 2), round(2.355 * size, 1), round(float(depth), 3)])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="results/principle")
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    args = parser.parse_args()
    jobs = [(args.data, name, i, pit) for name in FRAMES for i, pit in enumerate(FRAMES[name]["pits"] or SUSPECTS, 1)]
    rng = np.random.default_rng(3)
    for name in ("steel_a", "steel_b"):
        frame = Frame.load(name, args.data)
        clear = frame.lit.all(0) & (frame.to_edge >= 14)
        for pit in FRAMES[name]["pits"]:
            x, y = frame.to_cell(pit)
            clear &= np.hypot(frame.gx - x, frame.gy - y) > 26
        spots = np.argwhere(clear)
        for k in rng.choice(len(spots), CONTROLS, replace=False):
            jobs.append((args.data, name, "无坑", tuple(float(v) for v in frame.to_raw(spots[k][1], spots[k][0]))))
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [row for part in pool.map(examine, jobs) for row in part]
    plain = np.array([r[3] for r in rows if r[1] == "无坑"])
    low, middle, high = np.percentile(plain, [5, 50, 95])
    print(f"没有坑的地方：{len(plain)} 次，5% {low:.2f}，中位 {middle:.2f}，95% {high:.2f}")
    for name in FRAMES:
        mine = [r for r in rows if r[0] == name and r[1] != "无坑"]
        for i in sorted({r[1] for r in mine}):
            print(f"{name} 第 {i} 处：", "，".join(f"{r[2]} {r[3]:.2f}" for r in mine if r[1] == i))
    steel = [r for r in rows if r[0] != "aluminium" and r[1] != "无坑"]
    passed = [r for r in steel if r[3] > high]
    print(f"钢板通过 {len(passed)}/{len(steel)}，实测是预测的 {min(r[4] for r in passed)}～{max(r[4] for r in passed)} 倍，"
          f"中位 {np.median([r[4] for r in passed]):.2f} 倍")
    path = Path(args.out) / "third_colour.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["照片", "位置", "留出的颜色", "相关系数", "实测比预测_倍", "拟合宽度_mm", "拟合深度_mm"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
