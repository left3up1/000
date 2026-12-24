"""原理检验一：坑朝哪边变亮，和理论合不合。只看照片，不需要训练。

理论方向：背景亮度取对数后下降最快的方向，只用坑外的像素算。
实测方向：坑内明暗变化的一阶矩，由暗指向亮。对照是没有坑的随机位置。
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from frames import FRAMES, Frame, find_file, outline_mask, read_raw

HOLE, REACH = 28, 32     # 坑内半径、取背景时的权重半径，单位是同色像素（1 个约 0.27 mm）
CONTROLS = 150           # 每张钢板照片取几个无坑位置
SUSPECTS = [(2086, 1882), (2182, 1050)]  # 铝板上的两处疑似坑，原图像素


def load(name, folder, border=8):
    """返回三色平面、过曝标记和去掉板边的钢板范围。"""
    info = FRAMES[name]
    planes, clipped = read_raw(find_file(folder, info["file"]), info["bits"])
    return planes, clipped, ndi.binary_erosion(outline_mask(info["outline"], info["size"]), iterations=border)


def directions(planes, clipped, plate, xy, half=110):
    """三种颜色各给出 (理论方向, 实测方向, 偏差)，单位是度，y 轴向下；看不清时为 None。"""
    cx, cy = xy[0] / 2, xy[1] / 2
    x0, y0 = int(round(cx)), int(round(cy))
    rows, cols = planes[0].shape
    window = np.s_[max(0, y0 - half):min(rows, y0 + half + 1), max(0, x0 - half):min(cols, x0 + half + 1)]
    y, x = np.mgrid[window]
    x, y = x - cx, y - cy
    r, out = np.hypot(x, y), []
    linear = np.stack([np.ones_like(x), x, y], -1)
    curved = np.stack([np.ones_like(x), x / 50, y / 50, x * x / 2500, x * y / 2500, y * y / 2500], -1)
    for plane, clip in zip(planes, clipped):
        ok = (plate & ~ndi.binary_dilation(clip, iterations=2))[window] & (plane[window] > 4)
        log = np.log(np.maximum(ndi.gaussian_filter(plane[window], 1.0), 1))
        ring, hole = ok & (r >= HOLE), ok & (r < HOLE)
        if ring.sum() < 800 or hole.sum() < 0.85 * (r < HOLE).sum():
            out.append(None)
            continue
        w = np.exp(-r ** 2 / 4 / REACH ** 2)[ring]
        slope = np.linalg.lstsq(linear[ring] * w[:, None], log[ring] * w, rcond=None)[0]
        theory = np.degrees(np.arctan2(-slope[2], -slope[1]))
        back = np.linalg.lstsq(curved[ring] * w[:, None], log[ring] * w, rcond=None)[0]
        change, g = (log - curved @ back)[hole], np.exp(-r ** 2 / 2 / 12 ** 2)[hole]
        change = change - np.average(change, weights=g)
        seen = np.degrees(np.arctan2((g * change * y[hole]).sum(), (g * change * x[hole]).sum()))
        out.append((theory, seen, (seen - theory + 180) % 360 - 180))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="results/principle")
    args = parser.parse_args()
    rows, control = [], []
    for name in ("steel_a", "steel_b", "aluminium"):
        photo, pits = load(name, args.data), FRAMES[name]["pits"] or SUSPECTS
        for i, pit in enumerate(pits, 1):
            rows += [[name, i, c, *(round(float(v), 1) for v in d)] for c, d in zip("RGB", directions(*photo, pit)) if d]
        errors = [abs(r[5]) for r in rows if r[0] == name]
        print(f"{name}：{len(errors)} 个方向，平均差 {np.mean(errors):.1f} 度，30 度以内 {sum(e <= 30 for e in errors)} 个")
        if not FRAMES[name]["pits"]:
            continue
        frame, rng = Frame.load(name, args.data), np.random.default_rng(1)
        clear = frame.lit.all(0) & (frame.to_edge >= 9)
        for pit in pits:
            x, y = frame.to_cell(pit)
            clear &= np.hypot(frame.gx - x, frame.gy - y) > 20
        spots = np.argwhere(clear)
        for k in rng.choice(len(spots), CONTROLS, replace=False):
            control += [abs(d[2]) for d in directions(*photo, frame.to_raw(spots[k][1], spots[k][0])) if d]
    print(f"没有坑的地方：平均差 {np.mean(control):.1f} 度，30 度以内占 {np.mean(np.array(control) <= 30):.0%}")
    path = Path(args.out) / "directions.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["照片", "位置", "颜色", "理论方向_度", "实测方向_度", "偏差_度"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
