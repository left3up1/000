"""画公开铝板照片上的真坑：灯光倒影在坑的左边和右边时，变亮的方向正好相反。箭头由照片自己的光照背景算出。"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

from make_figure import FONTS, INK, MUTED
from plates import one_direction, photos, shrink

SHOW, TILE, GAP = (1, 4, 6), 300, 14   # 画哪几个坑；每格边长和间隔
EACH = 3                               # 每个坑、每一侧画几张


def view(picture, marks, dent):
    """返回 (坑和周围的照片, 理论方向, 实测方向)。"""
    width, height = Image.open(picture).size
    size = (640, round(640 * height / width))
    rgb = shrink(picture, size).astype(float)
    log, bright = np.log(ndi.gaussian_filter(rgb.mean(-1), 1.0) + 2), ndi.binary_dilation(rgb.max(-1) >= 250, iterations=2)
    masks = {k: shrink(p, size, True) > 0 for k, p in marks.items()}
    others = ndi.binary_dilation(np.any([m for k, m in masks.items() if k != dent] or [np.zeros_like(bright)], 0), iterations=4)
    found = one_direction(log, bright, others, masks[dent])
    if not found:
        return None
    y, x = np.where(masks[dent])
    half = 2.1 * np.sqrt(len(y) / np.pi) * width / 640
    cx, cy = x.mean() * width / 640, y.mean() * width / 640
    if min(cx, cy, width - cx, height - cy) < half:
        return None
    crop = Image.open(picture).convert("L").crop([int(cx - half), int(cy - half), int(cx + half), int(cy + half)])
    crop = np.asarray(crop.resize((TILE, TILE), Image.Resampling.LANCZOS)).astype(float)
    low, high = np.percentile(crop, [1, 99])   # 每格各自拉开明暗，暗处的坑才看得清
    return Image.fromarray(np.uint8(np.clip((crop - low) / max(high - low, 20) * 235 + 10, 0, 255))).convert("RGB"), found[0], found[1]


def arrow(pen, angle, colour, length=92, width=7):
    c, s, m = np.cos(np.radians(angle)), np.sin(np.radians(angle)), TILE / 2
    x0, y0, x1, y1 = m + 48 * c, m + 48 * s, m + (48 + length) * c, m + (48 + length) * s
    pen.line([x0, y0, x1, y1], fill=colour, width=width)
    for t in (2.6, -2.6):
        a = np.radians(angle) + t
        pen.line([x1, y1, x1 + 24 * np.cos(a), y1 + 24 * np.sin(a)], fill=colour, width=width)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plates", default="data/plates-11.08-fulldata-split")
    parser.add_argument("--out", default="results/plates")
    parser.add_argument("--font", help="中文字体文件")
    args = parser.parse_args()
    path = args.font or next((f for f in FONTS if Path(f).exists()), None)
    if path is None:
        parser.error("没找到中文字体，请用 --font 指定")
    font, found = {n: ImageFont.truetype(path, n) for n in (30, 36)}, photos(args.plates)
    sides = {(d, s): [] for d in SHOW for s in (0, 1)}
    for n, (picture, marks) in list(found.items()):
        for d in SHOW:
            if d not in marks or all(len(sides[d, s]) >= 40 for s in (0, 1)):
                continue
            seen = view(picture, marks, d)
            if seen and min(abs(seen[1]), 180 - abs(seen[1])) < 45:
                sides[d, int(abs(seen[1]) > 90)].append((int(n), *seen))
    left = 150
    canvas = Image.new("RGB", (left + 2 * EACH * (TILE + GAP) + 40, 120 + len(SHOW) * (TILE + GAP) + 60), "white")
    draw = ImageDraw.Draw(canvas)
    for s, words in enumerate(("灯光倒影在坑的左边：右边变亮", "灯光倒影在坑的右边：左边变亮")):
        draw.text((left + s * (EACH * (TILE + GAP) + 40), 30), words, font=font[36], fill=INK)
        for row, d in enumerate(SHOW):
            pick = sides[d, s]
            for col, k in enumerate(np.linspace(0, len(pick) - 1, min(EACH, len(pick))).astype(int)):
                _, crop, told, seen = pick[k]
                pen = ImageDraw.Draw(crop)
                arrow(pen, told, "white", width=11)
                arrow(pen, told, (30, 100, 220), width=6)
                canvas.paste(crop, (left + s * (EACH * (TILE + GAP) + 40) + col * (TILE + GAP), 100 + row * (TILE + GAP)))
            if s == 0:
                draw.text((0, 100 + row * (TILE + GAP) + TILE // 2 - 20), f"{d} 号坑", font=font[36], fill=INK)
    draw.text((left, canvas.height - 46), "蓝色箭头：只用坑外的光照背景算出的变亮方向。照片：DLR 飞机凹坑数据集，MIT 许可。", font=font[30], fill=MUTED)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    canvas.save(out / "真铝板.jpg", quality=90, subsampling=0)
    print("已保存", out / "真铝板.jpg", canvas.size, {k: len(v) for k, v in sides.items()})


if __name__ == "__main__":
    main()
