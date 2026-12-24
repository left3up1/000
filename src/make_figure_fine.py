"""画细网格小坑的成绩图。先跑 train_fine.py，以及 evaluate_fine.py 的 steel_b 和 --pair。"""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import fine
from evaluate_fine import BALLS, DEPTHS
from frames import FRAMES, blur, find_file, read_raw
from make_figure import FONTS, INK, MUTED, PAPER

GRAY, BLUE, ORANGE, S = "#9aa0a6", "#257de0", "#f47230", 2
SPOT = (2178, 1452)   # 左侧示例放在没见过的照片的这个位置，原图像素
REAL = (2085, 1885)   # 铝板上唯一的小坑报警


def table(path, columns):
    with open(path, encoding="utf-8-sig") as f:
        return {(int(r["钢球_mm"]), float(r["深度_mm"])): (float(r["坑口_mm"]), *[int(r[c]) / int(r["总数"]) for c in columns], int(r["总数"]))
                for r in csv.DictReader(f)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="results")
    parser.add_argument("--font", help="中文字体文件")
    args = parser.parse_args()
    font_path = args.font or next((f for f in FONTS if Path(f).exists()), None)
    if font_path is None:
        parser.error("没找到中文字体，请用 --font 指定")
    one = table(Path(args.out) / "small_pits_ai_steel_b.csv", ["物理规律查出", "AI查出"])
    two = table(Path(args.out) / "small_pits_ai_pair.csv", ["两张合起来"])
    deep = [(b, d) for d in DEPTHS[1:] for b in BALLS]
    single, pair = np.mean([one[k][2] for k in deep]), np.mean([two[k][1] for k in deep])
    canvas = Image.new("RGB", (1360 * S, 812 * S), PAPER)
    draw = ImageDraw.Draw(canvas)

    def text(x, y, words, size, fill=INK, anchor="la"):
        draw.text((x * S, y * S), words, font=ImageFont.truetype(font_path, size * S), fill=fill, anchor=anchor)

    def tile(pixels, x, y, side):
        image = Image.fromarray(np.uint8(np.clip(pixels, 0, 1) * 255))
        canvas.paste(image.resize((side * S, side * S), Image.Resampling.NEAREST), (x * S, y * S))

    text(30, 22, f"细网格 AI：1～3 mm 的仿真小坑，单张照片查出 {single:.0%}，两张合判查出 {pair:.1%}", 26)
    text(30, 60, "小坑按钢球压坑的形状仿真，放进没参与训练的真实照片，每种 32 个。还没有用真的小坑检验。", 15, MUTED)

    # ---- 左：小坑在照片里的样子 ----
    frame = fine.load("steel_b", args.data)
    cx, cy = frame.to_cell(SPOT)
    text(30, 100, "小坑在照片里的样子（每格 11 mm 见方）", 17)
    for i, ball in enumerate(BALLS):
        text(150 + i * 146, 132, f"{ball} mm 钢球", 14, MUTED, "ma")
    for j, depth in enumerate(DEPTHS):
        for i, ball in enumerate(BALLS):
            light = frame.light.copy()
            mark, radius = fine.ball_mark(ball, depth)
            fine.press(frame, light, cx, cy, mark, radius)
            x0, y0 = int(round(cx)), int(round(cy))
            crop = np.moveaxis(fine.expose(frame, light)[:, y0 - 20:y0 + 21, x0 - 20:x0 + 21], 0, -1)
            tile((crop / 255) ** (1 / 1.6), 82 + i * 146, 156 + j * 146, 136)
        text(72, 224 + j * 146, f"{depth:.2f}", 14, MUTED, "rm")
    text(30, 150, "深 mm", 13, MUTED, "ls")

    # ---- 右：查出比例 ----
    left, right = 760, 1300
    text(560, 100, "查出的比例", 17)
    for x, color, words in ((672, GRAY, "只看物理规律，单张"), (856, BLUE, "AI，单张"), (962, ORANGE, "AI，两张合判")):
        draw.ellipse([(x - 6) * S, 104 * S, (x + 6) * S, 116 * S], fill=color)
        text(x + 13, 110, words, 14, INK, "lm")

    def spot(value):
        return left + value * (right - left)

    for v in (0, 0.25, 0.5, 0.75, 1):
        draw.line([spot(v) * S, 146 * S, spot(v) * S, 590 * S], fill="#e6e8ea", width=S)
        text(spot(v), 138, f"{v:.0%}", 13, MUTED, "ms")
    y = 164
    for depth in DEPTHS:
        note = "极浅" if depth < 0.05 else "主指标"
        text(560, y, f"深 {depth:.2f} mm　{note}", 14, MUTED, "lm")
        for ball in BALLS:
            y += 34
            opening, plain, ai, _ = one[ball, depth]
            both = two[ball, depth][1]
            text(left - 22, y, f"坑口 {opening:.2f} mm", 14, INK, "rm")
            draw.line([spot(min(plain, ai, both)) * S, y * S, spot(max(plain, ai, both)) * S, y * S], fill="#d3d6da", width=2 * S)
            for value, color, r in ((plain, GRAY, 6), (both, ORANGE, 9), (ai, BLUE, 5.5)):
                if color != BLUE or abs(ai - both) > 0.01:  # 两者重合时画成橙圈套蓝点
                    draw.ellipse([(spot(value) - r - 1.5) * S, (y - r - 1.5) * S, (spot(value) + r + 1.5) * S, (y + r + 1.5) * S], fill=PAPER)
                draw.ellipse([(spot(value) - r) * S, (y - r) * S, (spot(value) + r) * S, (y + r) * S], fill=color)
        y += 42

    # ---- 下：真实照片上的报警 ----
    draw.line([30 * S, 612 * S, 1330 * S, 612 * S], fill="#e3e5e8", width=S)
    planes, _ = read_raw(find_file(args.data, FRAMES["aluminium"]["file"]), 12)
    px, py = REAL[0] // 2, REAL[1] // 2
    part = np.s_[py - 24:py + 25, px - 24:px + 25]
    photo = np.stack([p[part] for p in planes], -1)
    change = np.stack([blur(p, 0.7)[part] / np.maximum(blur(p, 10)[part], 1) - 1 for p in planes], -1)
    tile((photo / np.percentile(photo, 99.7, axis=(0, 1))) ** 0.8, 30, 632, 150)
    tile(change / 0.4 * 0.5 + 0.5, 190, 632, 150)
    text(364, 634, "真实照片上，每张只有 1 处小坑报警", 17)
    text(364, 668, "铝板（左图）：中心很黑，左红右绿，很像真坑，和粗网格找到的是同一处，要摸实物确认。", 14, MUTED)
    text(364, 694, "两张钢板照片：各 1 处，在另一张照片的同一位置都没有反应，应是误报。所以每块板要拍两个位置。", 14, MUTED)
    text(364, 732, "合判的报警线是在这两张照片上定的（最多允许 1 处误报），成绩可能略偏乐观。", 14, "#a33a2a")
    path = Path(args.out) / "细网格小坑.png"
    canvas.save(path, optimize=True)
    print("已保存", path)


if __name__ == "__main__":
    main()
