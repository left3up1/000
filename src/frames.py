"""读取原始图，得到工作网格上的三色亮度、有效区域和平滑的光照背景。"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

HEIGHT, WIDTH = 3000, 4096
CELL = 4                 # 粗网格：1 格 = 4 个同色像素 = 8 个原图像素，约 1.1 mm，查宽而浅的坑
FINE = 1                 # 细网格：1 格 = 1 个同色像素 = 2 个原图像素，约 0.27 mm，查小坑
MM_PER_PX = 25 / 183.3   # 由光学平台 25 mm 孔距量得，1 mm 约 7.3 个原图像素
CELL_MM = 2 * CELL * MM_PER_PX
MIN_LIGHT = 12           # 平均亮度低于它（按 0～255 算）的地方看不清，不判断

# 钢板轮廓沿用阶段交接代码里的人工标定；pits 是人工确认的凹坑，单位是原图像素。
# steel_b 与 steel_a 是同一块板。corners 是板的左上、右上角，坑的位置由它换算，用板上的黑点核对过，误差约 1 像素。
FRAMES = {
    "steel_a": dict(file="Image_20261210140054962_w4096_h3000_pBayerRG8.raw", bits=8, size=(1229, 900),
                    outline=[(166, 311), (754, 312), (745, 899), (228, 899), (165, 822)],
                    pits=[(1567, 1220), (1919, 1264), (2348, 1313)], corners=[(547, 1035), (2517, 1037)]),
    "steel_b": dict(file="G-X-M.raw", bits=12, size=(600, 439),
                    outline=[(93, 204), (369, 199), (372, 438), (99, 438)],
                    pits=[(1601, 1496), (1955, 1529), (2387, 1566)], corners=[(572, 1340), (2548, 1284)]),
    "aluminium": dict(file="L-M.raw", bits=12, size=(1229, 900),
                      outline=[(102, 218), (679, 218), (665, 810), (107, 774)], pits=[]),
}


def blur(values, sigma, **kw):
    return ndi.gaussian_filter(values, sigma, **kw)


def masked_blur(values, valid, sigma):
    """只用有效格子做平滑。"""
    return blur(np.where(valid, values, 0), sigma) / np.maximum(blur(valid.astype(np.float32), sigma), 1e-3)


def read_raw(path, bits):
    """返回按 0～255 折算的三色平面和过曝标记，大小都是原图的一半。"""
    raw = np.fromfile(path, np.uint8 if bits == 8 else "<u2")
    if raw.size != HEIGHT * WIDTH:
        raise ValueError(f"{path} 不是 {WIDTH} x {HEIGHT} 的 {bits} 位原始图")
    raw = raw.reshape(HEIGHT, WIDTH).astype(np.float32)
    value, top = (raw, 255) if bits == 8 else ((raw - 240) * (255 / 3855), 4070)  # 12 位图有 240 的黑电平
    planes = np.stack([value[::2, ::2], (value[::2, 1::2] + value[1::2, ::2]) / 2, value[1::2, 1::2]])
    clipped = np.stack([raw[::2, ::2] >= top, (raw[::2, 1::2] >= top) | (raw[1::2, ::2] >= top), raw[1::2, 1::2] >= top])
    return planes, clipped


def large_only(clipped, area=600):
    """只留大片过曝（约 45 平方毫米以上）。小亮点可能正是坑反出来的光，细网格里不能屏蔽。"""
    label, count = ndi.label(clipped)
    if not count:
        return clipped
    return np.isin(label, np.where(np.bincount(label.ravel())[1:] >= area)[0] + 1)


def outline_mask(outline, size):
    canvas = Image.new("L", (WIDTH // 2, HEIGHT // 2))
    scale = np.array([WIDTH // 2, HEIGHT // 2]) / np.array(size)
    ImageDraw.Draw(canvas).polygon([tuple(p) for p in np.array(outline) * scale], fill=1)
    return np.asarray(canvas, bool)


def find_file(folder, name):
    hits = sorted(Path(folder).rglob(name))
    if not hits:
        raise FileNotFoundError(f"{folder} 里找不到 {name}")
    return hits[0]


class Frame:
    """一张板的照片。light 是三色亮度，lit 是有效格子，field 是平滑后的光照背景。"""

    def __init__(self, path, bits, outline, size, min_light=MIN_LIGHT, cell=CELL):
        self.cell, self.cell_mm = cell, 2 * cell * MM_PER_PX
        self.back = 8.0 if cell == CELL else 16.0  # 光照背景的平滑尺度，单位是格
        planes, clipped = read_raw(path, bits)
        plate = outline_mask(outline, size)
        yy, xx = np.where(plate)
        self.x0, x1 = max(0, xx.min() - 12), min(WIDTH // 2, xx.max() + 13)
        self.y0, y1 = max(0, yy.min() - 12), min(HEIGHT // 2, yy.max() + 13)
        window = np.s_[self.y0:y1, self.x0:x1]
        inside = ndi.binary_erosion(plate[window], iterations=8)
        self.h, self.w = (n // cell for n in inside.shape)
        light, lit = [], []
        self.top = 255.0 if bits == 8 else (4070 - 240) * (255 / 3855)  # 过曝时的亮度
        for plane, clip in zip(planes, clipped):
            if cell == FINE:
                clip = large_only(clip)
            ok = (inside & ~ndi.binary_dilation(clip[window], iterations=2)
                  & (blur(plane[window], 12) >= min_light) & (plane[window] >= 0.4 * min_light))
            share = self._shrink(ok.astype(np.float32))
            mean = self._shrink(np.where(ok, plane[window], 0)) / np.maximum(share, 1e-3)
            light.append(np.where(share > 0.5, mean, 0))
            lit.append(share > 0.9)
        self.lit = np.stack(lit)
        self.light = np.where(self.lit, np.stack(light), 0).astype(np.float32)
        self.field = np.stack([masked_blur(a, v, 4.0 * CELL / cell) for a, v in zip(self.light, self.lit)])
        self.usable = self.lit.any(0)
        self.plate = self._shrink(plate[window].astype(np.float32)) > 0.5  # 整个板面，包括看不清的地方
        self.to_edge = ndi.distance_transform_edt(self.usable)
        self.gy, self.gx = np.mgrid[:self.h, :self.w].astype(np.float32)

    @classmethod
    def load(cls, name, folder, **kw):
        info = FRAMES[name]
        return cls(find_file(folder, info["file"]), info["bits"], info["outline"], info["size"], **kw)

    def _shrink(self, a):
        n = self.cell
        return a[:self.h * n, :self.w * n].reshape(self.h, n, self.w, n).mean((1, 3))

    def to_cell(self, xy):
        return (np.asarray(xy, float) / 2 - [self.x0, self.y0]) / self.cell - 0.5

    def to_raw(self, x, y):
        return 2 * (self.cell * (x + 0.5) + self.x0), 2 * (self.cell * (y + 0.5) + self.y0)


def move(x, y, marks, marks_to):
    """把一张照片里的位置换到另一张。marks、marks_to 是板上同样的两个点在两张照片里的位置，单位都是原图像素。"""
    (a0, a1), (b0, b1) = ([complex(*c) for c in m] for m in (marks, marks_to))
    z = b0 + (b1 - b0) / (a1 - a0) * (x + 1j * y - a0)
    return z.real, z.imag


def align(marks_from, marks_to, frame_from, frame_to):
    """两张照片之间的换算：frame_to 的每一格落在 frame_from 的哪里，以及转过的角度和放大倍数。

    marks_from、marks_to 是板上同样的两个点在各自照片里的位置，原图像素。
    """
    (a0, a1), (b0, b1) = ([complex(*c) for c in m] for m in (marks_to, marks_from))
    turn, n = (b1 - b0) / (a1 - a0), frame_from.cell
    x, y = move(*frame_to.to_raw(frame_to.gx, frame_to.gy), marks_to, marks_from)
    return ((y / 2 - frame_from.y0) / n - 0.5, (x / 2 - frame_from.x0) / n - 0.5), np.angle(turn), abs(turn)


def carry(name_from, name_to, frame_from, frame_to):
    """已登记的两张照片之间的换算，用板的左上角和右上角对位。"""
    return align(FRAMES[name_from]["corners"], FRAMES[name_to]["corners"], frame_from, frame_to)


def find_peaks(score, usable, keep=60):
    """按分数从高到低取互不相邻的局部最高点。"""
    top = (score == ndi.maximum_filter(score, size=9)) & usable
    ys, xs = np.where(top)
    chosen = []
    for i in np.argsort(score[ys, xs])[::-1]:
        if any(np.hypot(xs[i] - x, ys[i] - y) < 6.5 for x, y, _ in chosen):
            continue
        chosen.append((int(xs[i]), int(ys[i]), float(score[ys[i], xs[i]])))
        if len(chosen) >= keep:
            break
    return chosen


def ranks_of_pits(candidates, pits, radius=60):
    """candidates 是按分数排好的 (原图x, 原图y, ...)。返回每个真坑排第几，没找到为 None。"""
    ranks = []
    for px, py in pits:
        hit = [i for i, c in enumerate(candidates, 1) if np.hypot(c[0] - px, c[1] - py) <= radius]
        ranks.append(hit[0] if hit else None)
    return ranks


def needed(ranks):
    """找全所有坑要看几个候选，没找全返回 None。"""
    return None if any(r is None for r in ranks) else max(ranks)
