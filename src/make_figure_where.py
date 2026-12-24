"""两张图：三种颜色在每个位置朝哪边变亮；宽 10 mm 的坑，在每个位置要多深才能查出一半。都只从照片算。"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from check_sensitivity import PHOTOS, load, per_mrad
from frames import FRAMES, MM_PER_PX, find_file, read_raw
from make_figure import FONTS, INK, MUTED

UPPER = {"steel_a": 132, "steel_b": 176, "aluminium": 89}  # 每张照片从画面的哪一行开始取，mm
LEFT, WIDE, TALL = 95, 285, 275
SIDE, GAP, TOP = 640, 28, 66
SCALE = SIDE / WIDE
HIGH = int(TALL * SCALE)
LIGHTS = ((255, 92, 92), (80, 230, 110), (120, 170, 255))
HALF = 4.4            # 信噪比到多少能查出一半，见 check_sensitivity.py
WIDTH = 10            # 坑的半高宽，mm
STEPS = ((0.03, "#cce3fd"), (0.05, "#84b9f3"), (0.08, "#338ced"), (0.12, "#1b64be"), (99, "#0e3d7e"))
UNSEEN = "#e6e6e6"


def spot(name, x, y):
    """画面里的 mm 换成图上的像素。"""
    return (x - LEFT) * SCALE, (y - UPPER[name]) * SCALE


def plate_line(name):
    info = FRAMES[name]
    size = np.array([4096, 3000]) / np.array(info["size"]) * MM_PER_PX
    corners = [spot(name, *(np.array(p) * size)) for p in info["outline"]]
    return [*corners, corners[0]]


def sheet(extra, font):
    canvas = Image.new("RGB", (3 * SIDE + 2 * GAP, HIGH + TOP + extra), "white")
    draw = ImageDraw.Draw(canvas)
    for k, label in enumerate(PHOTOS.values()):
        draw.text((k * (SIDE + GAP), 4), label, font=font, fill=INK)
    return canvas, draw


def arrow_tile(name, folder):
    info, frame = FRAMES[name], load(name, folder)
    planes, _ = read_raw(find_file(folder, info["file"]), info["bits"])
    step, upper = 2 * MM_PER_PX, UPPER[name]
    part = np.stack([p[int(upper / step):int((upper + TALL) / step), int(LEFT / step):int((LEFT + WIDE) / step)] for p in planes], -1)
    dim = np.clip(part / np.percentile(part, 99.5), 0, 1) ** (1 / 1.6) * 150  # 压暗一点，箭头才看得清
    tile = Image.fromarray(np.uint8(dim)).resize((SIDE, HIGH), Image.Resampling.LANCZOS)
    pen = ImageDraw.Draw(tile)
    gy, gx = np.gradient(np.log(np.maximum(frame.field, 0.5)), axis=(1, 2))
    clear = frame.lit.all(0) & (frame.to_edge >= 5)
    for x in np.arange(LEFT + 20, LEFT + WIDE - 8, 35.0):
        for y in np.arange(upper + 32, upper + TALL - 8, 35.0):
            cx, cy = (int(round(v)) for v in frame.to_cell((x / MM_PER_PX, y / MM_PER_PX)))
            if not (0 <= cx < frame.w and 0 <= cy < frame.h and clear[cy, cx]):
                continue
            near = np.s_[max(0, cy - 2):cy + 3, max(0, cx - 2):cx + 3]
            x0, y0 = spot(name, x, y)
            for c, colour in enumerate(LIGHTS):
                a = np.arctan2(gy[c][near].mean(), gx[c][near].mean())
                x1, y1 = x0 + 35 * np.cos(a), y0 + 35 * np.sin(a)
                pen.line([x0, y0, x1, y1], fill=colour, width=6)
                for t in (2.55, -2.55):
                    pen.line([x1, y1, x1 + 13 * np.cos(a + t), y1 + 13 * np.sin(a + t)], fill=colour, width=6)
            pen.ellipse([x0 - 5, y0 - 5, x0 + 5, y0 + 5], fill="white")
    return tile


def depth_tile(name, folder):
    """返回图块，以及看得清的地方里能查到 0.05 mm 的比例。"""
    frame = load(name, folder)
    slope = HALF / np.maximum(per_mrad(frame, name), 1e-3)                     # 查出一半需要的坡度，mrad
    depth = slope / 1000 * WIDTH / 2.355 / np.exp(-0.5)                        # 高斯形坑：最陡处的坡度 = 0.6065 x 深度 / 半径
    clear = frame.lit.all(0) & (frame.to_edge >= 6)
    x, y = np.meshgrid(np.arange(SIDE) / SCALE + LEFT, np.arange(HIGH) / SCALE + UPPER[name])
    cx, cy = frame.to_cell(np.stack([x / MM_PER_PX, y / MM_PER_PX], -1)).transpose(2, 0, 1).round().astype(int)
    inside = (cx >= 0) & (cy >= 0) & (cx < frame.w) & (cy < frame.h)
    value = np.full(inside.shape, np.nan)
    value[inside] = np.where(clear, depth, np.nan)[cy[inside], cx[inside]]
    rgb = np.full((*inside.shape, 3), 255, np.uint8)
    mask = Image.new("L", (SIDE, HIGH))
    ImageDraw.Draw(mask).polygon(plate_line(name), fill=255)
    colour = lambda h: [int(h[i:i + 2], 16) for i in (1, 3, 5)]
    rgb[np.asarray(mask) > 0] = colour(UNSEEN)
    low = 0
    for high, shade in STEPS:
        rgb[(value > low) & (value <= high)] = colour(shade)
        low = high
    tile = Image.fromarray(rgb)
    pen = ImageDraw.Draw(tile)
    pen.line(plate_line(name), fill="#9a9a9a", width=2)
    for px, py in FRAMES[name]["pits"]:
        a, b = spot(name, px * MM_PER_PX, py * MM_PER_PX)
        pen.ellipse([a - 15, b - 15, a + 15, b + 15], outline="white", width=8)
        pen.ellipse([a - 13, b - 13, a + 13, b + 13], outline=INK, width=4)
    return tile, float(np.mean(depth[clear] <= 0.05))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="results/principle")
    parser.add_argument("--font", help="中文字体文件")
    args = parser.parse_args()
    path = args.font or next((f for f in FONTS if Path(f).exists()), None)
    if path is None:
        parser.error("没找到中文字体，请用 --font 指定")
    font, out = {n: ImageFont.truetype(path, n) for n in (38, 46)}, Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    canvas, _ = sheet(0, font[46])
    for k, name in enumerate(PHOTOS):
        canvas.paste(arrow_tile(name, args.data), (k * (SIDE + GAP), TOP))
    canvas.save(out / "光照方向.jpg", quality=92, subsampling=0)

    canvas, draw = sheet(210, font[46])
    for k, name in enumerate(PHOTOS):
        tile, share = depth_tile(name, args.data)
        canvas.paste(tile, (k * (SIDE + GAP), TOP))
        note = f"{share:.0%} 的地方能查到 0.05 mm"
        draw.text((k * (SIDE + GAP), TOP + HIGH + 8), note, font=font[38], fill=MUTED)
        print(PHOTOS[name], note)

    def key(x, y, shade, text):
        """一个图例，返回下一个从哪里开始。"""
        if shade:
            draw.rectangle([x, y + 4, x + 42, y + 44], fill=shade)
        else:
            draw.ellipse([x + 4, y + 7, x + 38, y + 41], outline=INK, width=5)
        draw.text((x + 54, y), text, font=font[38], fill=INK)
        return x + 54 + draw.textlength(text, font[38]) + 40

    y, low = TOP + HIGH + 84, None
    draw.text((0, y), "要多深才查得出一半", font=font[38], fill=INK)
    x = draw.textlength("要多深才查得出一半", font[38]) + 40
    for high, shade in STEPS:
        x = key(x, y, shade, f"{high} mm 以内" if low is None else f"{low} 以上" if high > 1 else f"{low}～{high}")
        low = high
    x = key(draw.textlength("要多深才查得出一半", font[38]) + 40, y + 62, UNSEEN, "太暗、过曝或贴边，没有算")
    key(x, y + 62, None, "真坑")
    canvas.save(out / "能查多浅.png")
    print("已保存", out / "光照方向.jpg", "和", out / "能查多浅.png", canvas.size)


if __name__ == "__main__":
    main()
