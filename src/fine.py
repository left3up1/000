"""细网格查小坑（约 0.5～3.5 mm 宽）。

分两步：先按物理规律挑出可疑点（每张照片几千个），再由 AI 逐个判断是不是坑。
小坑按表面斜率逐个渲染，边缘陡、只有几个像素大，所以用 3 倍超采样再加上镜头模糊。
"""
import numpy as np
from scipy import ndimage as ndi

from frames import FINE, FRAMES, Frame, blur
from measure import EFFECTIVE_MM
from physics import SCALES, contrast_and_slope, features

LENS_BLUR = 0.5   # 镜头模糊，单位是格
LOWEST = 2.0      # 物理规律的吻合强度低于它，不算可疑点
STRENGTH = [21 * i for i in range(len(SCALES))]  # features() 里每个尺度的第一列就是吻合强度
KEEP_OFF = 60     # 已知的大坑周围这么多格（约 16 mm）不参与训练，也不计误报


def load(name, folder):
    return Frame.load(name, folder, cell=FINE)


def away_from_known(frame, name):
    away = np.ones((frame.h, frame.w), bool)
    for p in FRAMES[name]["pits"]:
        x, y = frame.to_cell(p)
        away &= np.hypot(frame.gx - x, frame.gy - y) > KEEP_OFF
    return away


# ---- 表面形状：离中心 r（mm）处的坡度 ----
def ball_mark(diameter, depth):
    """直径 diameter 的钢球压入 depth，两者单位 mm。返回坡度函数和坑口半径。"""
    radius = np.sqrt(diameter * depth - depth ** 2)
    return (lambda r: np.where(r < radius, r / np.sqrt(np.maximum(diameter ** 2 / 4 - r ** 2, 1e-9)), 0.0)), radius


def soft_mark(width, depth, power=2.0, rim=0.0):
    """平滑的坑。width 是半高宽；power 越大，坑底越平、坑壁越陡；rim 是坑边隆起的比例。"""
    s = width / 2 / (2 * np.log(2)) ** (1 / power)

    def one(r, s):
        t = np.maximum(r, 1e-9) / s
        return power / 2 / s * t ** (power - 1) * np.exp(-0.5 * t ** power)

    return (lambda r: depth * (one(r, s) - rim * one(r, 1.6 * s))), 3.0 * s * (1.6 if rim else 1.0)


def press(frame, light, cx, cy, mark, reach, bump=False, aspect=1.0, angle=0.0):
    """在亮度图上压一个坑（就地修改），返回最大的明暗变化。reach 是坑的影响半径，mm。"""
    half = int(np.ceil(reach * max(aspect, 1 / aspect) / frame.cell_mm)) + 2
    x0, y0 = int(round(cx)), int(round(cy))
    ya, yb, xa, xb = y0 - half, y0 + half + 1, x0 - half, x0 + half + 1
    if ya < 0 or xa < 0 or yb > frame.h or xb > frame.w:
        return 0.0
    fine = (np.arange(3 * (2 * half + 1)) - 1) / 3
    gy, gx = np.meshgrid(ya + fine, xa + fine, indexing="ij")
    dx, dy = (gx - cx) * frame.cell_mm, (gy - cy) * frame.cell_mm
    c, s = np.cos(angle), np.sin(angle)
    a, b = (dx * c + dy * s) * aspect, (-dx * s + dy * c) / aspect
    r = np.hypot(a, b)
    pull = -mark(r) / np.maximum(r, 1e-9) * EFFECTIVE_MM / frame.cell_mm * (-1 if bump else 1)
    pa, pb = pull * a * aspect, pull * b / aspect
    where = [gy + pa * s + pb * c, gx + pa * c - pb * s]
    biggest = 0.0
    for k in range(3):
        now = ndi.map_coordinates(frame.field[k], where, order=1, mode="nearest")
        flat = ndi.map_coordinates(frame.field[k], [gy, gx], order=1, mode="nearest")
        ratio = np.clip(now / np.maximum(flat, 0.5), 0.1, 8).reshape(2 * half + 1, 3, 2 * half + 1, 3).mean((1, 3))
        ratio = blur(np.pad(ratio, 3, constant_values=1.0), LENS_BLUR)[3:-3, 3:-3]
        light[k, ya:yb, xa:xb] *= ratio
        ok = frame.lit[k, ya:yb, xa:xb]
        if ok.any():
            biggest = max(biggest, float(np.abs(ratio - 1)[ok].max()))
    return biggest


def expose(frame, light):
    """照片能记录的亮度有上限，超过就过曝。"""
    return np.where(frame.lit, np.minimum(light, frame.top), 0)


def scan(frame, light):
    """找可疑点，并给出每个点的特征。返回 (n, 2) 的 (x, y)、吻合强度、特征。"""
    x = features(frame, light)
    strength = x[..., STRENGTH].max(-1)
    clear = frame.usable & (frame.to_edge >= 4)
    ys, xs = np.where((strength == ndi.maximum_filter(strength, size=5)) & clear & (strength > LOWEST))
    r, _ = contrast_and_slope(frame, light)
    near = [f(r[k], size=n)[ys, xs] for n in (5, 11) for k in range(3) for f in (ndi.maximum_filter, ndi.minimum_filter)]
    more = np.stack(near + [frame.field[k][ys, xs] / frame.top for k in range(3)], 1)  # 附近最亮最暗的点，所在位置的亮度
    return np.stack([xs, ys], 1), strength[ys, xs], np.concatenate([x[ys, xs], more.astype(np.float32)], 1)
