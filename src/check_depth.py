"""原理检验五：反推的宽度和深度有多准。

把大小已知的仿真坑画进真实照片里没有坑的地方，再用 measure.py 反推，和真值比较。
这里只检验方法本身；真实的绝对深度还取决于相机和灯的高度，要用实物校准。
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

from frames import FRAMES, HEIGHT, MM_PER_PX, WIDTH, Frame, find_file, outline_mask, read_raw
from measure import EFFECTIVE_MM, measure

EACH = 40                # 每张钢板照片放几个坑
PIXEL = 2 * MM_PER_PX    # 一个同色像素的边长，mm


@lru_cache(None)
def load(name, folder):
    """三色平面、过曝标记和平滑的光照背景。"""
    info = FRAMES[name]
    planes, clipped = read_raw(find_file(folder, info["file"]), info["bits"])
    plate = outline_mask(info["outline"], info["size"])
    back = []
    for plane, clip in zip(planes, clipped):
        ok = (plate & ~clip).astype(np.float32)
        back.append(ndi.gaussian_filter(plane * ok, 16) / np.maximum(ndi.gaussian_filter(ok, 16), 1e-3))
    return planes, clipped, back


def recover(job):
    folder, name, xy, width, depth = job
    planes, clipped, back = load(name, folder)
    size, cx, cy = width / 2.355 / PIXEL, xy[0] / 2, xy[1] / 2
    half, x0, y0 = int(4 * size) + 4, int(cx), int(cy)
    window = np.s_[max(0, y0 - half):min(HEIGHT // 2, y0 + half + 1), max(0, x0 - half):min(WIDTH // 2, x0 + half + 1)]
    y, x = np.mgrid[window].astype(float)
    dx, dy = x - cx, y - cy
    pull = -depth / PIXEL ** 2 / size ** 2 * np.exp(-(dx ** 2 + dy ** 2) / 2 / size ** 2) * EFFECTIVE_MM  # 错位 = 坡度 x 等效距离
    painted = planes.copy()
    for c in range(3):
        moved = ndi.map_coordinates(back[c], [y + pull * dy, x + pull * dx], order=1, mode="nearest")
        painted[c][window] = planes[c][window] * np.clip(moved / np.maximum(back[c][window], 0.5), 0.2, 5)
    found = measure(painted, clipped, xy)
    return [name, round(width, 1), round(depth, 3), round(found["width"], 1), round(found["depth"], 3), "是" if found["steady"] else ""]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="results/principle")
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    args = parser.parse_args()
    rng, jobs = np.random.default_rng(21), []
    for name in ("steel_a", "steel_b"):
        frame = Frame.load(name, args.data)
        clear = frame.lit.all(0) & (frame.to_edge >= 15)
        for pit in FRAMES[name]["pits"]:
            x, y = frame.to_cell(pit)
            clear &= np.hypot(frame.gx - x, frame.gy - y) > 28
        spots = np.argwhere(clear)
        for k in rng.choice(len(spots), EACH, replace=False):
            place = tuple(float(v) for v in frame.to_raw(spots[k][1], spots[k][0]))
            jobs.append((args.data, name, place, float(rng.uniform(6, 14)), float(rng.uniform(0.05, 0.16))))
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(recover, jobs, chunksize=4))
    steady = [r for r in rows if r[5]]
    for label, column in (("宽度", 1), ("深度", 2)):
        error = np.array([r[column + 2] / r[column] - 1 for r in steady])
        print(f"{label}：能判断的 {len(steady)}/{len(rows)} 个里，误差中位 {np.median(error):+.0%}，典型 {np.median(np.abs(error)):.0%}，"
              f"30% 以内 {np.sum(np.abs(error) <= 0.3)} 个")
    path = Path(args.out) / "depth.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["照片", "真实宽度_mm", "真实深度_mm", "反推宽度_mm", "反推深度_mm", "两次估算一致"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
