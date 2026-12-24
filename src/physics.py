"""物理规律：坑让表面倾斜，看上去就像把那一小块的光照背景错开了一点。

设 B(x) 是没有坑时的光照背景，坑在 x 处让法线倾斜，则看到的亮度约为 B(x + u(x))，u 指向坑中心。
所以每种颜色朝哪边变亮，由背景光的走势决定，可以从照片本身算出来，不需要另外标定灯的位置。
凹坑和凸包的 u 方向相反；划痕和污迹改变的是反光能力，不服从这个规律。
"""
import numpy as np
from scipy import ndimage as ndi

from frames import blur, masked_blur

SCALES = (1.25, 2.0, 3.2, 5.0)  # 找坑的尺度（高斯半径），单位是格


def contrast_and_slope(frame, light):
    """每种颜色相对背景的明暗 r，以及背景亮度取对数后的梯度 g。"""
    back = np.stack([masked_blur(a, v, frame.back) for a, v in zip(light, frame.lit)])
    fine = np.stack([masked_blur(a, v, 0.75) for a, v in zip(light, frame.lit)])
    r = np.where(frame.lit, fine / np.maximum(back, 1e-3) - 1, 0)
    if getattr(frame, "known_slope", None) is not None:  # 灯的方向已知，不用从光照背景反推，见 washers.py
        return r.astype(np.float32), frame.known_slope
    log_back = np.log(np.maximum(back, 0.5))
    g = np.stack([[ndi.sobel(b, 1) / 8, ndi.sobel(b, 0) / 8] for b in log_back])
    return r.astype(np.float32), g.astype(np.float32)


def match(frame, light, channels=(0, 1, 2)):
    """逐尺度比较实际明暗和物理规律预测的方向。

    strength：各颜色合起来，沿预测方向的信号有多强（凹坑为正，凸包为负）；agree：方向吻合程度，1 为完全吻合。
    另外用三种颜色解出每个位置的倾斜量和反光变化。
    """
    r, g = contrast_and_slope(frame, light)
    lit = frame.lit.astype(np.float32)
    steep = np.hypot(g[:, 0], g[:, 1]) + 1e-4
    scales = []
    for s in SCALES:
        num = den = energy = 0
        along, across, spot = [], [], []
        for c in channels:
            share = np.maximum(blur(lit[c], s), 0.2)
            smooth = blur(r[c], s) / share
            dx, dy = ndi.sobel(smooth, 1) / 8 * s, ndi.sobel(smooth, 0) / 8 * s
            power = dx * dx + dy * dy
            around = np.maximum(blur(lit[c], 12), 0.05)
            noise2 = blur(power * lit[c], 12) / around + 1e-7
            weight = lit[c] / noise2
            a = -(dx * g[c, 0] + dy * g[c, 1]) / steep[c]
            b = (dx * g[c, 1] - dy * g[c, 0]) / steep[c]
            num = num + weight * steep[c] * a
            den = den + weight * steep[c] ** 2
            energy = energy + weight * power
            noise = np.sqrt(noise2)
            along.append(a / noise)
            across.append(b / noise)
            dog = smooth - blur(r[c], 2.5 * s) / np.maximum(blur(lit[c], 2.5 * s), 0.2)
            spot.append(dog / (np.sqrt(blur(dog * dog * lit[c], 12) / around) + 1e-4))
        scales.append(dict(size=s, strength=num / np.sqrt(den + 1e-9), agree=num / np.sqrt((den + 1e-9) * (energy + 1e-9)),
                           reach=num / (den + 1e-9), along=along, across=across, spot=spot))
    left, right = np.zeros((frame.h, frame.w, 3, 3)), np.zeros((frame.h, frame.w, 3))
    for c in channels:
        noise2 = blur(r[c] ** 2 * lit[c], 12) / np.maximum(blur(lit[c], 12), 0.05) + 1e-6
        weight = lit[c] / noise2
        row = np.stack([g[c, 0], g[c, 1], np.ones_like(r[c]) * 0.02], -1)
        left += weight[..., None, None] * row[..., None] * row[..., None, :]
        right += (weight * r[c])[..., None] * row
    for k in range(3):
        left[..., k, k] += 1e-2
    tilt = np.linalg.solve(left, right[..., None])[..., 0].astype(np.float32)
    return r, g, scales, tilt


def strongest(scales):
    """不训练，只看物理规律时每个位置的分数。"""
    return np.max([s["strength"] for s in scales], 0)


def features(frame, light, channels=(0, 1, 2)):
    """交给模型的特征：物理规律的吻合情况、倾斜场是否向中心汇聚、反光变化、是否细长，以及光照条件。"""
    r, g, scales, tilt = match(frame, light, channels)
    out = []
    for m in scales:
        s = m["size"]
        out += [m["strength"], m["agree"], np.clip(m["reach"], -50, 50), *m["along"], *m["across"], *m["spot"],
                np.mean(m["spot"], 0), np.std(m["spot"], 0)]
        out.append(m["strength"] / (np.sqrt(blur(m["strength"] ** 2, 3 * s)) + 0.05))
        ux, uy, stain = (blur(tilt[..., k], s) for k in range(3))
        inward = -(ndi.sobel(ux, 1) + ndi.sobel(uy, 0)) / 8 * s
        swirl = (ndi.sobel(uy, 1) - ndi.sobel(ux, 0)) / 8 * s
        shear = np.hypot((ndi.sobel(ux, 1) - ndi.sobel(uy, 0)) / 8 * s, (ndi.sobel(uy, 1) + ndi.sobel(ux, 0)) / 8 * s)
        usual = np.sqrt(blur(inward ** 2 + shear ** 2, 12)) + 1e-3
        out += [inward / usual, np.abs(swirl) / usual, shear / usual, stain]
        mean = np.mean([blur(r[c], s) for c in channels], 0)
        xx, yy, xy = blur(mean, 0.7, order=(0, 2)), blur(mean, 0.7, order=(2, 0)), blur(mean, 0.7, order=(1, 1))
        middle, spread = (xx + yy) / 2 * s * s, np.sqrt(((xx - yy) / 2) ** 2 + xy ** 2) * s * s
        out += [middle + spread, middle - spread]
    out += [np.hypot(g[c, 0], g[c, 1]) for c in channels]
    out += [blur(frame.lit[c].astype(np.float32), 4) for c in channels]
    out.append(np.minimum(frame.to_edge, 15))
    return np.nan_to_num(np.stack(out, -1).astype(np.float32), posinf=0, neginf=0)


def relight(frame, light, shift):
    """表面倾斜后的亮度：每个位置改看 x + shift 处的光照背景，原有的纹理和噪声保留。"""
    where = [frame.gy + shift[1], frame.gx + shift[0]]
    return np.stack([a * np.clip(ndi.map_coordinates(f, where, order=1, mode="nearest") / np.maximum(f, 0.5), 0.2, 5)
                     for a, f in zip(light, frame.field)])


def dent_shift(frame, cx, cy, size, reach, aspect=1.0, angle=0.0, rim=0.0):
    """一个坑造成的错位场。size 是高斯半径，reach 是最大错位量（正为凹、负为凸），单位都是工作格。"""
    dx, dy = frame.gx - cx, frame.gy - cy
    a = (dx * np.cos(angle) + dy * np.sin(angle)) * aspect
    b = (-dx * np.sin(angle) + dy * np.cos(angle)) / aspect
    q = a * a + b * b

    def slope(radius):
        e = np.exp(-q / 2 / radius ** 2)
        return a / radius ** 2 * e * aspect, b / radius ** 2 * e / aspect

    ga, gb = slope(size)
    if rim:
        ra, rb = slope(1.7 * size)
        ga, gb = ga - rim * ra, gb - rim * rb
    k = reach * size * np.exp(0.5)
    return -k * (ga * np.cos(angle) - gb * np.sin(angle)), -k * (ga * np.sin(angle) + gb * np.cos(angle))
