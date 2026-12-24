"""画实拍的明暗变化图：真坑是成对的彩色亮斑，划痕是黑线。不用 AI。先跑 check_direction.py。"""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from frames import FRAMES, MM_PER_PX, blur, find_file, read_raw
from make_figure import FONTS, INK, MUTED

NAME = "steel_b"
LEFT, UPPER, WIDE, TALL = 1120, 1400, 1360, 720  # 上半部分取原图的哪一块，1 个画面像素 = 1 个原图像素
SCRATCH = (1932, 2010)                           # 放大示例用的划痕
NOTES = [((1240, 480), (1200, 440), (1244, 476), "划痕"), ((915, 600), (825, 570), (919, 586), "划痕"),
         ((668, 640), (600, 668), (672, 624), "划痕，局部反光")]
ARROWS = {"R": (222, 60, 50), "G": (40, 170, 80), "B": (50, 110, 235)}


def tone(change, full):
    """灰色表示没有变化，每种颜色单独变亮或变暗。"""
    return Image.fromarray(np.uint8(np.clip(change / full / 2 + 0.5, 0, 1) * 255))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="results/principle")
    parser.add_argument("--font", help="中文字体文件")
    args = parser.parse_args()
    font_path = args.font or next((f for f in FONTS if Path(f).exists()), None)
    if font_path is None:
        parser.error("没找到中文字体，请用 --font 指定")
    out = Path(args.out)
    with open(out / "directions.csv", encoding="utf-8-sig") as f:
        theory = {(int(r["位置"]), r["颜色"]): np.radians(float(r["理论方向_度"])) for r in csv.DictReader(f) if r["照片"] == NAME}
    planes, _ = read_raw(find_file(args.data, FRAMES[NAME]["file"]), FRAMES[NAME]["bits"])
    fine, soft = (np.stack([blur(p, a) / np.maximum(blur(p, b), 1) - 1 for p in planes], -1) for a, b in ((1.0, 14), (2.2, 18)))
    canvas = Image.new("RGB", (WIDE, 1136), "white")
    draw = ImageDraw.Draw(canvas)
    font = {size: ImageFont.truetype(font_path, size) for size in (26, 28)}

    def tag(x, y, words):
        draw.rounded_rectangle([x - 8, y - 4, x + draw.textlength(words, font=font[26]) + 8, y + 32], 6, fill=(20, 20, 20))
        draw.text((x, y), words, font=font[26], fill="white")

    # ---- 上：整体 ----
    part = fine[UPPER // 2:(UPPER + TALL) // 2, LEFT // 2:(LEFT + WIDE) // 2]
    canvas.paste(tone(part, 0.25).resize((WIDE, TALL), Image.Resampling.BICUBIC), (0, 0))
    pits = FRAMES[NAME]["pits"]
    for i, (px, py) in enumerate(pits, 1):
        x, y = px - LEFT, py - UPPER
        draw.ellipse([x - 62, y - 62, x + 62, y + 62], outline="white", width=4)
        tag(x + 70 if i < 3 else x - 190, y - 60, f"{i} 号坑")
    for start, end, place, words in NOTES:
        draw.line([*start, *end], fill="white", width=3)
        tag(*place, words)
    draw.line([30, 690, 30 + 25 / MM_PER_PX, 690], fill="white", width=5)
    draw.text((30, 650), "25 mm", font=font[26], fill="white")
    # ---- 下：放大，右上角的箭头是理论方向 ----
    side, half = 310, 44
    for i, (px, py) in enumerate([*pits, SCRATCH], 1):
        cx, cy, x0, y0 = int(px) // 2, int(py) // 2, (i - 1) * 350, 776
        canvas.paste(tone(soft[cy - half:cy + half, cx - half:cx + half], 0.16).resize((side, side), Image.Resampling.BICUBIC), (x0, y0))
        draw.rectangle([x0, y0, x0 + side, y0 + side], outline=(120, 120, 120))
        draw.text((x0, y0 - 40), f"{i} 号坑" if i <= len(pits) else "划痕", font=font[28], fill=INK)
        if i > len(pits):
            continue
        ox, oy = x0 + side - 62, y0 + 62
        draw.ellipse([ox - 58, oy - 58, ox + 58, oy + 58], fill="white")
        for colour, paint in ARROWS.items():
            a = theory[i, colour]
            ex, ey = ox + 50 * np.cos(a), oy + 50 * np.sin(a)
            draw.line([ox, oy, ex, ey], fill=paint, width=6)
            for turn in (2.6, -2.6):
                draw.line([ex, ey, ex + 17 * np.cos(a + turn), ey + 17 * np.sin(a + turn)], fill=paint, width=6)
    draw.text((0, 1096), "箭头是理论算出的变亮方向：红、绿、蓝各一个", font=font[26], fill=MUTED)
    draw.text((1050, 1096), "划痕在三种颜色里一起变暗", font=font[26], fill=MUTED)
    path = out / "明暗变化.jpg"
    canvas.save(path, quality=92, subsampling=0)
    print("已保存", path)


if __name__ == "__main__":
    main()
