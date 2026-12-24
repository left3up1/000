"""现有算法：按阶段交接代码的思路重写，多尺度找紧凑的亮暗斑。旧图上的前 20 个候选与交接结果完全一致。"""
import numpy as np
from scipy import ndimage as ndi

from frames import FRAMES, blur, find_file, outline_mask, read_raw

EDGE_LIMIT = 60  # 去贴边规则：离板边不到这么多原图像素的候选不要


def baseline_candidates(name, folder, keep=60):
    """返回 (原图x, 原图y, 分数, 离板边多少原图像素)，按分数从高到低。"""
    info = FRAMES[name]
    planes, clipped = read_raw(find_file(folder, info["file"]), info["bits"])
    plate = outline_mask(info["outline"], info["size"])
    inside = ndi.binary_erosion(plate, iterations=8)
    score, best = np.zeros(plate.shape, np.float32), np.zeros(plate.shape, np.float32)

    def smooth(plane, valid, sigma):
        weight = blur(valid.astype(np.float32), sigma)
        return blur(np.where(valid, plane, 0), sigma) / np.maximum(weight, 1e-5), weight

    for plane, clip in zip(planes, clipped):
        valid = inside & ~ndi.binary_dilation(clip, iterations=2) & (plane >= 5) & (blur(plane, 12) >= 12)
        for sigma in (5, 9, 15, 24):
            fine, cover = smooth(plane, valid, sigma)
            back, cover_back = smooth(plane, valid, 3.5 * sigma)
            relative = (fine - back) / np.maximum(back, 12)
            dxx, dyy, dxy = (blur(relative, 2, order=o) for o in ((0, 2), (2, 0), (1, 1)))
            det, trace = dxx * dyy - dxy * dxy, dxx + dyy
            roundness = np.clip(4 * det / np.maximum(trace * trace, 1e-10), 0, 1) ** 0.5
            unit = max(0.007, float(np.quantile(np.abs(relative[valid]), 0.75)))
            strength = np.where(valid & (cover > 0.96) & (cover_back > 0.68), np.abs(relative) * roundness / unit, 0)
            better = strength > score
            best[better], score[better] = sigma, strength[better]
    ys, xs = np.where((score == ndi.maximum_filter(score, size=19)) & (score > 2))
    to_edge, chosen = 2 * ndi.distance_transform_edt(plate), []
    for i in np.argsort(score[ys, xs])[::-1]:
        x, y, sigma = int(xs[i]), int(ys[i]), float(best[ys[i], xs[i]])
        if any(np.hypot(x - a, y - b) < max(26, 1.5 * sigma, 1.5 * s) for a, b, s, _ in chosen):
            continue
        chosen.append((x, y, sigma, float(score[y, x])))
        if len(chosen) >= keep:
            break
    return [(2 * x, 2 * y, s, float(to_edge[y, x])) for x, y, _, s in chosen]
