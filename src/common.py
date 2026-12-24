"""读取 BayerRG8 原始图，得到钢板区域、有效像素，以及三种颜色相对背景的明暗图。"""
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

HEIGHT, WIDTH = 3000, 4096
# 前景钢板轮廓，坐标取自 1229 x 900 缩略图（沿用阶段交接代码里的人工标定，换图要重新标）
BOARD_POLYGON = [(166, 311), (754, 312), (745, 899), (228, 899), (165, 822)]
# 人工确认的三个凹坑，原图像素坐标
PITS = np.array([(1567, 1220), (1919, 1264), (2348, 1313)], float)
MATCH_RADIUS = 60  # 候选离真坑不超过多少原图像素算找到
CELL = 4           # AI 工作网格：颜色网格再缩小 4 倍，1 格 = 8 个原图像素


@dataclass
class Board:
    planes: np.ndarray   # (3, h, w)，R/G/B 灰度，颜色网格（原图的一半）
    valid: np.ndarray    # (3, h, w)，去掉板边、过暗、过曝后的有效像素
    roi: np.ndarray      # (h, w)，钢板区域
    x0: int              # 裁剪区左上角在颜色网格里的坐标
    y0: int


def masked_blur(plane, valid, sigma):
    """只用有效像素做高斯平滑，返回平滑结果和有效权重。"""
    weight = ndi.gaussian_filter(valid.astype(np.float32), sigma)
    smooth = ndi.gaussian_filter(np.where(valid, plane, 0), sigma)
    return smooth / np.maximum(weight, 1e-5), weight


def load_board(path):
    raw = np.fromfile(path, np.uint8)
    if raw.size != HEIGHT * WIDTH:
        raise ValueError(f"{path} 应为 {HEIGHT * WIDTH} 字节的 BayerRG8 原始图，实际 {raw.size} 字节")
    raw = raw.reshape(HEIGHT, WIDTH)
    red, green1, green2, blue = raw[::2, ::2], raw[::2, 1::2], raw[1::2, ::2], raw[1::2, 1::2]
    canvas = Image.new("L", (WIDTH // 2, HEIGHT // 2))
    scale = np.array([WIDTH // 2, HEIGHT // 2]) / np.array([1229, 900])
    ImageDraw.Draw(canvas).polygon([tuple(p) for p in np.array(BOARD_POLYGON) * scale], fill=1)
    grid = np.asarray(canvas, bool)
    yy, xx = np.where(grid)
    x0, x1 = max(0, xx.min() - 12), min(grid.shape[1], xx.max() + 13)
    y0, y1 = max(0, yy.min() - 12), min(grid.shape[0], yy.max() + 13)
    sub = np.s_[y0:y1, x0:x1]
    roi = grid[sub]
    planes = np.stack([red[sub].astype(np.float32),
                       (green1[sub].astype(np.float32) + green2[sub]) / 2,
                       blue[sub].astype(np.float32)])
    clipped = np.stack([red[sub] == 255, (green1[sub] == 255) | (green2[sub] == 255), blue[sub] == 255])
    interior = ndi.binary_erosion(roi, iterations=8)
    valid = np.array([interior & ~ndi.binary_dilation(c, iterations=2) & (p >= 5) & (ndi.gaussian_filter(p, 12) >= 12)
                      for p, c in zip(planes, clipped)])
    return Board(planes, valid, roi, int(x0), int(y0))


def ranks_of_pits(candidates):
    """candidates 按分数从高到低，元素为 (原图x, 原图y, 分数)。返回每个真坑排第几，找不到为 None。"""
    ranks = []
    for px, py in PITS:
        hit = [i for i, (x, y, _) in enumerate(candidates, 1) if np.hypot(x - px, y - py) <= MATCH_RADIUS]
        ranks.append(hit[0] if hit else None)
    return ranks
