"""估算一个坑的宽度和深度：找一个坑的形状，使它造成的明暗和三种颜色的照片都对得上。

深度的绝对值取决于相机和灯的高度。这里按相机离板 460 mm、由光斑大小推出等效距离 372 mm 计算。
用镜头核对过：焦距 12 mm，像素 3.45 µm，反推相机离板约 486 mm，等效距离约 394 mm。两者只差 5%，和焦距的公差相当，
所以没有改这个数；算出的深度可能偏大约 5%，还没有用量过深度的坑确认。同一套设备拍的坑之间可以互相比较。
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares

from frames import HEIGHT, MM_PER_PX, WIDTH

EFFECTIVE_MM = 372.0
WIDEST = 32.0  # 坑的高斯半径上限（同色像素），到了上限说明分不清是坑还是背景


def _terms(x, y):
    return np.stack([np.ones_like(x), y, y * y, x, x * y, x * x], -1)


def _fit(planes, clipped, xy, half):
    cx, cy = xy[0] / 2, xy[1] / 2
    x0, y0 = int(round(cx)), int(round(cy))
    ya, yb = max(0, y0 - half), min(HEIGHT // 2, y0 + half + 1)
    xa, xb = max(0, x0 - half), min(WIDTH // 2, x0 + half + 1)
    ys, xs = np.mgrid[ya:yb:2, xa:xb:2].astype(float)
    xs, ys = xs - cx, ys - cy
    logs, good = [], []
    for plane, clip in zip(planes, clipped):
        ok = ~ndi.binary_dilation(clip, iterations=2)[ya:yb, xa:xb]
        weight = ndi.gaussian_filter(ok.astype(np.float32), 1.5)
        smooth = ndi.gaussian_filter(np.where(ok, plane[ya:yb, xa:xb], 0), 1.5) / np.maximum(weight, 1e-3)
        logs.append(np.log(np.maximum(smooth, 1))[::2, ::2])
        good.append(((weight > 0.98) & (smooth > 4))[::2, ::2])
    if all(ok.sum() < 200 for ok in good):  # 三种颜色都太暗或过曝，量不了
        return np.nan, np.nan, True, tuple(xy)

    def shift(p):
        px, py, size, reach, stretch, angle = p
        dx, dy, c, s, r = xs - px, ys - py, np.cos(angle), np.sin(angle), np.exp(stretch)
        a, b = (dx * c + dy * s) * r, (-dx * s + dy * c) / r
        e = reach / size * np.exp(0.5 - (a * a + b * b) / 2 / size ** 2)
        ga, gb = a * r * e, b / r * e
        return -(ga * c - gb * s), -(ga * s + gb * c)

    def misfit(p, noise):
        ux, uy = shift(p) if p is not None else (0, 0)
        terms, out = _terms((xs + ux) / half, (ys + uy) / half), []
        for log, ok, n in zip(logs, good, noise):
            if ok.sum() >= 200:  # 光照背景用二次曲面表示，每次直接解出
                k = np.linalg.lstsq(terms[ok], log[ok], rcond=None)[0]
                out.append((log[ok] - terms[ok] @ k) / n)
        return out

    noise = [1.0] * 3
    flat = iter(misfit(None, noise))
    noise = [max(0.004, 1.4826 * float(np.median(np.abs(d - np.median(d))))) if ok.sum() >= 200 and (d := next(flat)) is not None else 1.0
             for ok in good]
    best = None
    for reach in (25.0, -25.0):
        for size in (9.0, 16.0):
            found = least_squares(lambda p: np.concatenate(misfit(p, noise)), [0, 0, size, reach, 0, 0], loss="soft_l1", max_nfev=60,
                                  bounds=([-14, -14, 4, -120, -0.6, -3.2], [14, 14, WIDEST, 120, 0.6, 3.2]))
            if best is None or found.cost < best.cost:
                best = found
    size, reach = best.x[2], best.x[3]
    size_mm, tilt = 2 * size * MM_PER_PX, 2 * reach * MM_PER_PX / EFFECTIVE_MM
    return 2.355 * size_mm, tilt * size_mm * np.exp(0.5), size > 0.97 * WIDEST, (2 * (cx + best.x[0]), 2 * (cy + best.x[1]))


def measure(planes, clipped, xy):
    """用大小两个窗口各估一次。返回半高宽（mm）、深度（mm，凹为正、凸为负）、两次深度是否一致。

    另外给出两次各自的宽度，和估出的坑中心（原图像素），用来检查宽度稳不稳。
    """
    fits = [_fit(planes, clipped, xy, half) for half in (56, 44)]
    width, depth = np.mean([f[0] for f in fits]), np.mean([f[1] for f in fits])
    steady = not any(f[2] for f in fits) and abs(fits[0][1] - fits[1][1]) <= 0.3 * abs(depth)
    return dict(width=float(width), depth=float(depth), steady=bool(steady),
                widths=[float(f[0]) for f in fits], centre=tuple(np.mean([f[3] for f in fits], 0)))


def size_and_depth(planes, clipped, xy):
    """给报警的位置报宽度和深度（mm），估不准的为 None。

    又浅又缓的坑，深度还稳，宽度却很依赖从哪里量起：旧照片上 2 号坑的起点挪 1.6 mm，宽度就从 17.9 mm 变成 10.9 mm。
    所以从估出的坑中心再量一遍，几次的宽度相差三成以上，就不报宽度。
    """
    first = measure(planes, clipped, xy)
    if not first["steady"]:
        return None, None
    widths = first["widths"] + measure(planes, clipped, first["centre"])["widths"]
    return first["width"] if np.ptp(widths) <= 0.3 * first["width"] else None, first["depth"]
