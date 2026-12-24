"""仿真：1 mm 上下的小坑，照片里的像素够不够。只用物理规律，不训练。

现在的 AI 用 1.1 mm 一格的网格，看不了小坑。这里换成 0.27 或 0.55 mm 一格，往真实照片里放小坑，
报警线取整张照片上（已知坑除外）最强的响应，也就是要求零误报。镜头模糊按半个同色像素计。
--zoom 2.1 相当于把现在约 12 mm 的镜头换成 25 mm，这时沿用现有照片的噪声，只能当参考。
"""
import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

import frames
import physics
from measure import EFFECTIVE_MM


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="results")
    parser.add_argument("--frame", choices=["steel_a", "steel_b"], default="steel_b")
    parser.add_argument("--cell", type=int, choices=[1, 2], default=1, help="1 是 0.27 mm 一格，2 是 0.55 mm 一格")
    parser.add_argument("--zoom", type=float, default=1.0)
    parser.add_argument("--widths", type=float, nargs="+", default=[0.5, 0.7, 1.0], help="坑的半高宽，mm")
    parser.add_argument("--depths", type=float, nargs="+", default=[0.02, 0.05, 0.10], help="坑的深度，mm")
    args = parser.parse_args()
    frames.CELL, k = args.cell, 4 / args.cell
    physics.BACK = 8.0 * k / (2 if args.cell == 1 else 1)
    frame = frames.Frame.load(args.frame, args.data)
    frame.field = np.stack([frames.masked_blur(a, v, 4.0 * k) for a, v in zip(frame.light, frame.lit)])
    cell_mm = 2 * args.cell * frames.MM_PER_PX
    pits = np.array([frame.to_cell(p) for p in frames.FRAMES[args.frame]["pits"]])
    away = np.min([np.hypot(frame.gx - x, frame.gy - y) for x, y in pits], 0) > 16 * k
    clear = frame.usable & away
    plain = physics.strongest(physics.match(frame, frame.light)[2])
    alarm = frames.find_peaks(np.where(clear & (frame.to_edge >= 3 * k), plain, -9), clear & (frame.to_edge >= 3 * k), keep=1)[0][2]
    spots, rng, rows = np.argwhere(clear & (frame.to_edge >= 6 * k)), np.random.default_rng(3), []
    for width in args.widths:
        size = width / 2.355 / cell_mm * args.zoom
        for depth in args.depths:
            tilt = depth / (width / 2.355) / np.exp(0.5)
            reach = tilt * EFFECTIVE_MM / cell_mm
            shift, placed, r = np.zeros((2, frame.h, frame.w), np.float32), [], int(6 * size) + 2
            for _ in range(3000):
                if len(placed) >= 60:
                    break
                cy, cx = spots[rng.integers(len(spots))]
                if any(np.hypot(cx - x, cy - y) < 9 * size + 3 for x, y in placed):
                    continue
                part = np.s_[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1]
                dx, dy = frame.gx[part] - cx, frame.gy[part] - cy
                pull = reach / size * np.exp(0.5 - (dx * dx + dy * dy) / 2 / size ** 2)
                shift[0][part] -= dx * pull
                shift[1][part] -= dy * pull
                placed.append((cx, cy))
            change = np.stack([frames.blur(a, 0.5 / args.cell) for a in physics.relight(frame, np.ones_like(frame.light), shift)])
            score = physics.strongest(physics.match(frame, np.where(frame.lit, frame.light * change, 0))[2])
            hit = sum(bool(score[max(0, y - 2):y + 3, max(0, x - 2):x + 3].max() >= alarm) for x, y in placed)
            rows.append([args.frame, args.zoom, args.cell, width, depth, hit, len(placed)])
            print(f"{args.frame} 镜头 x{args.zoom:g} 宽 {width:g} mm 深 {depth:.2f} mm：查出 {hit}/{len(placed)}", flush=True)
    path = Path(args.out) / "small_pits" / f"{args.frame}_zoom{args.zoom:g}_cell{args.cell}_{'_'.join(f'{w:g}' for w in args.widths)}mm.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["照片", "镜头放大", "网格", "宽度_mm", "深度_mm", "查出", "总数"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
