"""按阶段交接代码的思路重写的现有算法：多尺度找紧凑亮暗斑，保留前 20 个候选。"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from common import load_board, masked_blur, ranks_of_pits

EDGE_LIMIT = 60  # 去贴边规则：离板边不到这么多原图像素的候选不要


def candidates(board, keep=20):
    score = np.zeros(board.roi.shape, np.float32)
    best_sigma = np.zeros(board.roi.shape, np.float32)
    for plane, valid in zip(board.planes, board.valid):
        for sigma in (5, 9, 15, 24):
            fine, cover = masked_blur(plane, valid, sigma)
            back, cover_back = masked_blur(plane, valid, 3.5 * sigma)
            relative = (fine - back) / np.maximum(back, 12)
            dxx = ndi.gaussian_filter(relative, 2, order=(0, 2))
            dyy = ndi.gaussian_filter(relative, 2, order=(2, 0))
            dxy = ndi.gaussian_filter(relative, 2, order=(1, 1))
            det, trace = dxx * dyy - dxy * dxy, dxx + dyy
            roundness = np.clip(4 * det / np.maximum(trace * trace, 1e-10), 0, 1) ** 0.5
            scale = max(0.007, float(np.quantile(np.abs(relative[valid]), 0.75)))
            strength = np.where(valid & (cover > 0.96) & (cover_back > 0.68), np.abs(relative) * roundness / scale, 0)
            better = strength > score
            best_sigma[better] = sigma
            score[better] = strength[better]
    peaks = (score == ndi.maximum_filter(score, size=19)) & (score > 2)
    ys, xs = np.where(peaks)
    chosen = []
    for i in np.argsort(score[ys, xs])[::-1]:
        x, y, sigma = int(xs[i]), int(ys[i]), float(best_sigma[ys[i], xs[i]])
        if any(np.hypot(x - a, y - b) < max(26, 1.5 * sigma, 1.5 * s) for a, b, s, _ in chosen):
            continue
        chosen.append((x, y, sigma, float(score[y, x])))
        if len(chosen) >= keep:
            break
    edge = 2 * ndi.distance_transform_edt(board.roi)
    return [(2 * (x + board.x0), 2 * (y + board.y0), s, float(edge[y, x])) for x, y, _, s in chosen]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, help="BayerRG8 原始图")
    parser.add_argument("--out", default="results", help="结果文件夹")
    args = parser.parse_args()
    found = candidates(load_board(args.raw))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "baseline_candidates.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["排名", "x", "y", "分数", "离板边_px"])
        writer.writerows([i, x, y, round(s, 3), round(e)] for i, (x, y, s, e) in enumerate(found, 1))
    inner = [c for c in found if c[3] >= EDGE_LIMIT]
    print("现有算法，三个坑的排名：", ranks_of_pits([c[:3] for c in found]))
    print("加去贴边规则后：", ranks_of_pits([c[:3] for c in inner]), f"剩 {len(inner)} 个候选")


if __name__ == "__main__":
    main()
