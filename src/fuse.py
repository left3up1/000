"""同一块钢板换个位置再拍一张，两张合起来判断。detect.py 的合判也用这里的算法。

直接运行时，拿旧照片和没见过的照片看真坑和误报能拉开多少，结果写进 pair.csv，
并把合判的报警线存进 alarm_pair.json，detect.py 合判时要用。先跑 train.py。
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from evaluate import heat_maps, weakest_and_strongest
from frames import FRAMES, Frame, blur, carry, find_peaks, ranks_of_pits


def combine(first, second, heat_a, heat_b, where):
    """粗网格：两张热力图换算到第一张的坐标，取平均。where 是 align() 或 carry() 给出的换算。

    返回合判的热力图、两张都看得清的范围，以及换算好的两张热力图。
    """
    a, b = (blur(h, 0.8) * f.usable for h, f in ((heat_a, first), (heat_b, second)))
    # 换算到同一坐标，各取 3 x 3 格内的最大值，容许约 1 格的对位误差
    b = ndi.maximum_filter(ndi.map_coordinates(b, where, order=1), 3)
    a = ndi.maximum_filter(a, 3)
    both = first.usable & (ndi.map_coordinates(second.usable.astype(float), where, order=1) > 0.9)
    return blur((a + b) / 2, 0.6) * both, both, (a, b)


def best_near(points, score, x, y, radius):
    """(x, y) 周围 radius 格以内可疑点的最高分，没有就是 0。"""
    near = np.hypot(points[:, 0] - x, points[:, 1] - y) <= radius
    return float(score[near].max()) if near.any() else 0.0


def within(ok, x, y):
    """格子坐标 (x, y) 在不在范围 ok 里。"""
    return bool(0 <= x < ok.shape[1] - 1 and 0 <= y < ok.shape[0] - 1 and ok[int(round(y)), int(round(x))])


def merge_points(found_a, found_b, there, back, ok, reach=5):
    """细网格：两张照片的可疑点合起来打分，从高到低逐个给出 (x, y, 合判的分数, 第一张的分数, 第二张的分数)。

    found_a、found_b 是两张照片各自的 (可疑点, 把握)，there、back 是来回两个方向的换算，ok 是第一张上两张都看得清的范围。
    两张的可疑点都要算，哪怕另一张的同一处没有反应（那一张记 0 分）；reach 格以内算同一处，只给一次。
    """
    (pa, sa), (pb, sb), (wy, wx), (ay, ax) = found_a, found_b, there, back
    places = []
    for (x, y), s in zip(pa, sa):
        if within(ok, x, y):
            places.append(((x, y), s, best_near(pb, sb, wx[y, x], wy[y, x], reach)))
    for (x, y), s in zip(pb, sb):
        u, v = ax[y, x], ay[y, x]
        if within(ok, u, v):
            places.append(((u, v), best_near(pa, sa, u, v, reach), s))
    given = []
    for (x, y), one, two in sorted(places, key=lambda p: -(p[1] + p[2]) / 2):
        if all(np.hypot(x - a, y - b) > reach for a, b in given):
            given.append((x, y))
            yield float(x), float(y), float((one + two) / 2), float(one), float(two)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data")
    parser.add_argument("--work", default="work")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    first, second = Frame.load("steel_a", args.data), Frame.load("steel_b", args.data)
    maps = [heat_maps(name, frame, args.work, "rgb")[1] for name, frame in (("steel_a", first), ("steel_b", second))]
    if not all(maps):
        parser.error(f"{args.work}/ 里没有模型，先跑 python src/train.py")
    heat, both, _ = combine(first, second, *(np.mean([h for _, h in m], 0) for m in maps), carry("steel_b", "steel_a", second, first)[0])
    found = [(*first.to_raw(x, y), s) for x, y, s in find_peaks(heat, both)]
    ranks = ranks_of_pits(found, FRAMES["steel_a"]["pits"])
    worst, rest = weakest_and_strongest(found, ranks)
    if None in ranks:
        print(f"注意：有 {ranks.count(None)} 个真坑没找到，下面只按找到的算")
    alarm = round((worst + rest) / 2, 3)  # 和单张的报警线一样，取最弱的真坑和最强的误报的中点
    print(f"两张照片合起来：三个坑的排名 {ranks}，最弱的真坑 {worst:.2f}，最强的误报 {rest:.2f}；报警线 {alarm}")
    (out / "alarm_pair.json").write_text(json.dumps({"alarm": alarm}), encoding="utf-8")
    with open(out / "pair.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["排名", "x", "y", "合判分数", "几号真坑"])
        writer.writerows([i, round(x), round(y), round(s, 3), ranks.index(i) + 1 if i in ranks else ""] for i, (x, y, s) in enumerate(found, 1))


if __name__ == "__main__":
    main()
