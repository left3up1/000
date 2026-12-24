"""画初步验证图：左边是 AI（多色光）的前 10 个候选，右边是真坑、误报特写和各方法对比。"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

from common import HEIGHT, MATCH_RADIUS, PITS, WIDTH, load_board, ranks_of_pits
from baseline import EDGE_LIMIT, candidates
from summarize import average_candidates

FONTS = ["C:/Windows/Fonts/msyh.ttc", "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", "/System/Library/Fonts/PingFang.ttc"]
INK, MUTED, PAPER, REAL, OTHER = "#16232B", "#5B6B75", "#F7F8F8", "#FFD23F", "#FFFFFF"
VIEW = (500, 1010, 2540, 3000)                       # 左图取景范围，原图像素
FALSE_ALARMS = [(2080, 1488), (1768, 1720), (1752, 1208)]  # 看起来是划痕或污迹的误报
S = 2                                                # 两倍像素，放大也清楚


def relative(plane, clipped, fine, back):
    ok = ~ndi.binary_dilation(clipped, iterations=2)
    kept = np.where(ok, plane, 0)
    a = ndi.gaussian_filter(kept, fine) / np.maximum(ndi.gaussian_filter(ok * 1.0, fine), 1e-3)
    b = ndi.gaussian_filter(kept, back) / np.maximum(ndi.gaussian_filter(ok * 1.0, back), 1e-3)
    return np.where(ok, (a - b) / np.maximum(b, 10), 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, help="BayerRG8 原始图")
    parser.add_argument("--work", default="work")
    parser.add_argument("--out", default="results/车壳凹坑_AI初步验证.png")
    parser.add_argument("--font", help="中文字体文件")
    args = parser.parse_args()
    font_path = args.font or next((f for f in FONTS if Path(f).exists()), None)
    if font_path is None:
        parser.error("没找到中文字体，请用 --font 指定")

    board = load_board(args.raw)
    found, _ = average_candidates(args.work, "rgb_plain", board)
    green, _ = average_candidates(args.work, "g_plain", board)
    if not found or not green:
        parser.error("work/ 里没有训练结果，先跑 train_probe.py 的 rgb 和 g 两种设置")
    old = candidates(board)
    bars = [("现有算法", max(ranks_of_pits([c[:3] for c in old])), "#7A8B95"),
            ("AI（多色光）", max(ranks_of_pits(found)), "#1F7A8C"),
            ("AI（只用绿色通道）", max(ranks_of_pits(green)), "#9DB4BC"),
            ("现有算法 + 去掉贴边候选", max(ranks_of_pits([c[:3] for c in old if c[3] >= EDGE_LIMIT])), "#7A8B95")]

    raw = np.fromfile(args.raw, np.uint8).reshape(HEIGHT, WIDTH).astype(np.float32)
    planes = np.stack([raw[::2, ::2], (raw[::2, 1::2] + raw[1::2, ::2]) / 2, raw[1::2, 1::2]])
    clipped = np.stack([raw[::2, ::2] == 255, (raw[::2, 1::2] == 255) | (raw[1::2, ::2] == 255), raw[1::2, 1::2] == 255])
    maps = [relative(p, c, 2.2, 32) for p, c in zip(planes, clipped)]

    image = Image.new("RGB", (1256 * S, 790 * S), PAPER)
    draw = ImageDraw.Draw(image)

    def text(x, y, words, size, fill=INK, anchor="la", outline=False):
        extra = dict(stroke_width=2 * S, stroke_fill="#101010") if outline else {}
        draw.text((x * S, y * S), words, font=ImageFont.truetype(font_path, size * S), fill=fill, anchor=anchor, **extra)

    def ring(x, y, r, color, width):
        draw.ellipse([(x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S], outline=color, width=int(width * S))

    def closeup(px, py, x, y, half=60, side=166):
        cx, cy = int(px // 2), int(py // 2)
        patch = np.stack([m[cy - half:cy + half + 1, cx - half:cx + half + 1] for m in maps], -1)
        tile = Image.fromarray(np.uint8(np.clip(patch / 0.16 * 127 + 128, 0, 255))).resize((side * S, side * S), Image.Resampling.BICUBIC)
        image.paste(tile, (x * S, y * S))

    left, top, width, height = 30, 98, 640, 624
    x0, y0, x1, y1 = VIEW
    photo = np.stack([p[y0 // 2:y1 // 2, x0 // 2:x1 // 2] for p in planes], -1)
    photo = Image.fromarray(np.uint8(255 * (photo / 255) ** (1 / 1.8))).resize((width * S, height * S), Image.Resampling.BICUBIC)
    image.paste(photo, (left * S, top * S))
    zoom, ranks = width / (x1 - x0), ranks_of_pits(found)
    text(30, 24, f"AI 初步验证：前 {max(ranks)} 个候选里包含全部 3 个真凹坑，误报里有划痕和污迹", 25)
    text(30, 62, "训练只用仿真凹坑，没用任何真凹坑样本；8 次训练结果取平均。圆圈旁的数字是 AI 排名。", 15, MUTED)
    for i, (x, y, _) in enumerate(found[:10], 1):
        if i in ranks:
            j = ranks.index(i)
            cx, cy = left + (PITS[j][0] - x0) * zoom, top + (PITS[j][1] - y0) * zoom
            ring(cx, cy, 19, REAL, 3)
            text(cx, cy - 32, f"坑{j + 1} · 第{i}", 15, REAL, "mm", outline=True)
        else:
            cx, cy = left + (x - x0) * zoom, top + (y - y0) * zoom
            ring(cx, cy, 13, OTHER, 1.5)
            crowded = any(0 < p[0] - x < 260 and abs(p[1] - y) < 120 for p in PITS)
            to_left = crowded or cx + 19 > left + width - 22
            text(cx - 18 if to_left else cx + 18, cy, str(i), 14, OTHER, "rm" if to_left else "lm", outline=True)
    ring(38, 745, 8, "#C79A00", 3)
    text(54, 745, "真凹坑（人工确认）", 14, MUTED, "lm")
    ring(207, 745, 7, MUTED, 1.5)
    text(222, 745, "其他候选（按误报计）", 14, MUTED, "lm")

    text(700, 98, "真凹坑：一团紧凑的暗斑，紧挨着亮斑", 17)
    for j, x in enumerate((700, 880, 1060)):
        closeup(*PITS[j], x, 128)
        text(x, 300, f"坑{j + 1}  AI 第 {ranks[j]}", 14, MUTED)
    text(700, 352, "典型误报：细长的划痕或污迹", 17)
    for (px, py), x in zip(FALSE_ALARMS, (700, 880, 1060)):
        rank = next((i for i, c in enumerate(found, 1) if np.hypot(c[0] - px, c[1] - py) <= MATCH_RADIUS), None)
        closeup(px, py, x, 382)
        text(x, 554, f"AI 第 {rank}", 14, MUTED)
    text(700, 606, "找全 3 个坑，需要人工看几个候选？", 17)
    for i, (label, value, color) in enumerate(bars):
        y = 640 + 27 * i
        text(700, y + 9, label, 14, INK, "lm")
        draw.rectangle([905 * S, (y + 1) * S, (905 + value * 17) * S, (y + 18) * S], fill=color)
        text(913 + value * 17, y + 9, str(value), 14, INK, "lm")
    text(700, 757, "只有 1 帧图、3 个坑：能说明方向可行，不能当作检出率。", 14, "#A33A2A")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    image.save(args.out, optimize=True)
    print("已保存", args.out)


if __name__ == "__main__":
    main()
