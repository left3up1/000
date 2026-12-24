"""同一块钢板在两个位置各拍一张，把两张的分数取平均，看真坑和误报的差距能拉开多少。先跑 train.py。"""
import argparse

import numpy as np
from scipy import ndimage as ndi

from evaluate import heat_maps
from frames import FRAMES, Frame, blur, carry, find_peaks, ranks_of_pits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--work", default="work")
    args = parser.parse_args()
    first, second = Frame.load("steel_a", args.data), Frame.load("steel_b", args.data)
    where, _, _ = carry("steel_b", "steel_a", second, first)
    scores = []
    for name, frame in (("steel_a", first), ("steel_b", second)):
        usable, maps = heat_maps(name, frame, args.work, "rgb")
        scores.append((usable, blur(np.mean([h for _, h in maps], 0), 0.8) * usable))
    (use_a, a), (use_b, b) = scores
    # 换算到同一坐标，各取 3 x 3 格内的最大值，容许约 1 格的对位误差
    b = ndi.maximum_filter(ndi.map_coordinates(b, where, order=1), 3)
    a = ndi.maximum_filter(a, 3)
    both = use_a & (ndi.map_coordinates(use_b.astype(float), where, order=1) > 0.9)
    found = [(*first.to_raw(x, y), s) for x, y, s in find_peaks(blur((a + b) / 2, 0.6) * both, both)]
    ranks = ranks_of_pits(found, FRAMES["steel_a"]["pits"])
    worst = min(found[r - 1][2] for r in ranks)
    rest = max(c[2] for i, c in enumerate(found, 1) if i not in ranks)
    print(f"两张照片合起来：三个坑的排名 {ranks}，最弱的真坑 {worst:.2f}，最强的误报 {rest:.2f}")


if __name__ == "__main__":
    main()
