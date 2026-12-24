"""原理检验四：三种颜色各贡献多少，现在的灯光方向离理想还差多远。不需要训练。

一、只看物理规律、不训练，换不同的颜色组合，看找全 3 个真坑要看几个候选；
二、按实测的光照梯度和板面噪声，算每个位置能把坡度测多准，再和三个光照方向相隔 120 度的理想情况比较。
"""
import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np

from frames import FRAMES, Frame, blur, find_peaks, needed, ranks_of_pits
from physics import contrast_and_slope, match, strongest

SIZE = 3.2  # 按多大的坑来量噪声（高斯半径，单位是格）


def rank_with(frame, name, channels):
    _, _, scales, _ = match(frame, frame.light, channels)
    usable = frame.usable & (frame.to_edge >= 2)
    peaks = find_peaks(np.where(usable, strongest(scales), -9), usable)
    return needed(ranks_of_pits([(*frame.to_raw(x, y), s) for x, y, s in peaks], FRAMES[name]["pits"]))


def sensitivity(weight, g):
    """坡度在最难测和最好测的方向上的灵敏度，反光变化也当作未知数。weight 是噪声方差的倒数，g 是对数光照梯度。"""
    tilt = np.einsum("ci,cij,cik->ijk", weight, g, g)
    mixed = np.einsum("ci,cij->ij", weight, g)
    left = tilt - mixed[:, :, None] * mixed[:, None, :] / weight.sum(0)[:, None, None]
    return np.sqrt(np.maximum(np.linalg.eigvalsh(left), 0)).T


def lights(frame):
    """返回三种颜色两两之间光照方向的夹角（中位数），以及换成理想方向后灵敏度变成几倍（最难测、最好测）。"""
    r, g = contrast_and_slope(frame, frame.light)
    clear = frame.lit.all(0) & (frame.to_edge >= 4)
    weight = np.stack([1 / (blur((blur(a, SIZE) - blur(a, 2.5 * SIZE)) ** 2, 12) + 1e-9) for a in r])[:, clear]
    g = np.moveaxis(g, 1, -1)[:, clear]
    angle, strength = np.arctan2(g[..., 1], g[..., 0]), np.hypot(g[..., 0], g[..., 1])
    apart = [float(np.median(np.abs((np.degrees(angle[a] - angle[b]) + 180) % 360 - 180))) for a, b in combinations(range(3), 2)]
    spread = angle[0] + np.arange(3)[:, None] * 2 * np.pi / 3  # 强度不变，只把三个方向改成相隔 120 度
    ideal = np.stack([strength * np.cos(spread), strength * np.sin(spread)], -1)
    now, best = sensitivity(weight, g), sensitivity(weight, ideal)
    return apart, [float(np.median(b / np.maximum(a, 1e-9))) for a, b in zip(now, best)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="results/principle")
    args = parser.parse_args()
    frames = {name: Frame.load(name, args.data) for name in ("steel_a", "steel_b")}
    rows = []
    for count in (1, 2, 3):
        for channels in combinations(range(3), count):
            found = [rank_with(frame, name, channels) for name, frame in frames.items()]
            rows.append(["".join("RGB"[c] for c in channels), *(n or "没找全" for n in found)])
            print("只看规律，用", *rows[-1])
    for name, frame in frames.items():
        apart, gain = lights(frame)
        print(f"{name}：光照方向夹角 红绿 {apart[0]:.0f}、红蓝 {apart[1]:.0f}、绿蓝 {apart[2]:.0f} 度；"
              f"改成相隔 120 度，最难测方向的灵敏度 {gain[0]:.1f} 倍，最好测方向 {gain[1]:.1f} 倍")
    path = Path(args.out) / "colours.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["颜色", "steel_a要看几个", "steel_b要看几个"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
