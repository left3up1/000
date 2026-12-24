"""画第二版的对比图。先跑 train.py、evaluate.py，以及 detect.py 的 steel_a 和 steel_b。"""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from baseline import EDGE_LIMIT, baseline_candidates
from evaluate import heat_maps
from frames import FRAMES, Frame, blur, carry, find_file, needed, ranks_of_pits, read_raw
from relief import height_map, shade
from train import candidates

FONTS = ["C:/Windows/Fonts/msyh.ttc", "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", "/System/Library/Fonts/PingFang.ttc"]
INK, MUTED, PAPER, REAL, GRAY, BLUE = "#191919", "#666666", "#ffffff", "#ffd23f", "#b9bdc2", "#257de0"
VERSION1 = {"steel_a": 10, "steel_b": 12}  # 第一版 AI 的成绩，见 v1/
S = 2


def crop(image, scale, box):
    return image.crop(tuple(int(round(v * scale)) for v in box))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--work", default="work")
    parser.add_argument("--out", default="results")
    parser.add_argument("--font", help="中文字体文件")
    args = parser.parse_args()
    font_path = args.font or next((f for f in FONTS if Path(f).exists()), None)
    if font_path is None:
        parser.error("没找到中文字体，请用 --font 指定")
    canvas = Image.new("RGB", (1360 * S, 1062 * S), PAPER)
    draw = ImageDraw.Draw(canvas)

    def text(x, y, words, size, fill=INK, anchor="la", halo=False):
        extra = dict(stroke_width=2 * S, stroke_fill="#101010") if halo else {}
        draw.text((x * S, y * S), words, font=ImageFont.truetype(font_path, size * S), fill=fill, anchor=anchor, **extra)

    def ring(x, y, r, color, width):
        draw.ellipse([(x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S], outline=color, width=int(width * S))

    taken = []

    def label(x, y, r, words, size, fill, order, limits):
        """把标签放在圆圈旁边第一个不挡别人的位置。"""
        font = ImageFont.truetype(font_path, size * S)
        w, h = draw.textlength(words, font=font) / S + 6, size + 6
        spots = {"右": (x + r + 2, y - h / 2), "左": (x - r - 2 - w, y - h / 2), "下": (x - w / 2, y + r + 1), "上": (x - w / 2, y - r - 1 - h)}

        def clash(box):
            a, b = box
            outside = a < limits[0] or a + w > limits[1]
            return 1e4 * outside + sum(max(0, min(a + w, c + e) - max(a, c)) * max(0, min(b + h, d + f) - max(b, d)) for c, d, e, f in taken)

        a, b = min((spots[k] for k in order), key=clash)
        taken.append((a, b, w, h))
        text(a + w / 2, b + h / 2, words, size, fill, "mm", halo=True)

    def paste(image, x, y, w, h):
        canvas.paste(image.convert("RGB").resize((int(w * S), int(h * S)), Image.Resampling.BICUBIC), (int(x * S), int(y * S)))

    # ---- 上排：没见过的照片，现有算法和新 AI ----
    info = FRAMES["steel_b"]
    frame, pits = Frame.load("steel_b", args.data), info["pits"]
    planes, _ = read_raw(find_file(args.data, info["file"]), info["bits"])
    usable, maps = heat_maps("steel_b", frame, args.work, "rgb")
    heat = np.mean([h for _, h in maps], 0)
    new, old = candidates(frame, heat, usable), baseline_candidates("steel_b", args.data)
    box, w, h = (590, 1330, 2560, 2690), 640, 442  # 取景范围，原图像素
    zoom = w / (box[2] - box[0])
    photo = np.clip(np.moveaxis(planes, 0, -1) / 255, 0, 1) ** (1 / 2.0)
    text(30, 22, "新 AI 在没见过的照片上，前 3 名正好是 3 个真凹坑", 27)
    text(30, 62, "同一块钢板换了位置重拍，这张照片没参与训练和调参。数字是候选的排名，黄圈是人工确认的凹坑。", 15, MUTED)

    def place(px, py, left):
        return left + (px - box[0]) * zoom, 130 + (py - box[1]) * zoom

    rank_old, rank_new = ranks_of_pits(old, pits), ranks_of_pits(new, pits)
    text(30, 98, f"现有算法：要看 {needed(rank_old)} 个候选才能找全", 18)
    paste(crop(Image.fromarray(np.uint8(photo * 255)), 0.5, box), 30, 130, w, h)
    others = [(i, *place(c[0], c[1], 30)) for i, c in enumerate(old[:needed(rank_old)], 1) if i not in rank_old]
    taken += [(x - 11, y - 11, 22, 22) for _, x, y in others] + [(x - 17, y - 17, 34, 34) for x, y in (place(*p, 30) for p in pits)]
    for _, x, y in others:
        ring(x, y, 11, "#ffffff", 1.5)
    for j, (p, r) in enumerate(zip(pits, rank_old), 1):
        x, y = place(*p, 30)
        ring(x, y, 17, REAL, 3)
        label(x, y, 17, f"坑{j} · 第{r}", 15, REAL, "上左下右", (30, 30 + w))
    for i, x, y in others:
        label(x, y, 11, str(i), 13, "#ffffff", "右左下上", (30, 34 + w))
    text(690, 98, f"新 AI：前 {needed(rank_new)} 个就找全", 18)
    dim = photo.mean(-1, keepdims=True) * np.array([0.55, 0.60, 0.68])
    glow = np.zeros(photo.shape[:2], np.float32)
    big = np.asarray(Image.fromarray(blur(heat, 0.8) * usable).resize((frame.w * 4, frame.h * 4), Image.Resampling.BICUBIC))
    glow[frame.y0:frame.y0 + frame.h * 4, frame.x0:frame.x0 + frame.w * 4] = big
    a = np.clip((glow - 0.25) / 0.6, 0, 1)[..., None]
    hot = np.stack([np.ones_like(glow), 0.35 + 0.6 * np.clip(glow, 0, 1), 0.15 * np.ones_like(glow)], -1)
    paste(crop(Image.fromarray(np.uint8(np.clip(dim * (1 - a) + hot * a, 0, 1) * 255)), 0.5, box), 690, 130, w, h)
    for j, (p, r) in enumerate(zip(pits, rank_new), 1):
        x, y = place(*p, 690)
        ring(x, y, 17, REAL, 3)
        text(x, y + 30, f"坑{j} · 第{r}", 15, REAL, "mm", halo=True)
    text(1322, 584, "橙色越亮，AI 越认为是凹坑", 13, MUTED, "ra")

    # ---- 下排左：由颜色反算的起伏 ----
    first = Frame.load("steel_a", args.data)
    depths = {1: [], 2: [], 3: []}  # 两张照片各自估算的深度
    for name in ("steel_a", "steel_b"):
        with open(Path(args.out) / f"candidates_{name}.csv", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                for j, (px, py) in enumerate(FRAMES[name]["pits"], 1):
                    if row["估算深度_mm"] and np.hypot(float(row["x"]) - px, float(row["y"]) - py) <= 60:
                        depths[j].append(float(row["估算深度_mm"]))
    text(30, 618, "从颜色反算的板面起伏（真实数据，不是示意图）", 18)

    def relief_panel(f, height, view, x, y, tall):
        full = Image.new("RGB", (4096 // 2, 3000 // 2), "#1f1f1f")
        full.paste(shade(f, height), (f.x0, f.y0))
        scale = tall / (view[3] - view[1])
        paste(crop(full, 0.5, view), x, y, (view[2] - view[0]) * scale, tall)
        return lambda px, py: (x + (px - view[0]) * scale, y + (py - view[1]) * scale)

    both = height_map(first, [(frame, carry("steel_b", "steel_a", frame, first))])
    at = relief_panel(first, both, (1250, 1030, 2560, 1730), 30, 650, 318)
    for j, p in enumerate(FRAMES["steel_a"]["pits"], 1):
        x, y = at(*p)
        ring(x, y, 27, REAL, 2.5)
        near = min(x, 30 + 595 - 72)
        text(near, y + 41, f"坑{j}", 14, REAL, "mm", halo=True)
        if depths[j]:
            low, high = min(depths[j]), max(depths[j])
            words = f"{low:.2f}" if high - low < 0.005 else f"{low:.2f}～{high:.2f}"
            text(near, y + 60, f"深约 {words} mm", 13, "#ffffff", "mm", halo=True)
    text(30, 976, "钢板，由两张不同位置的照片合起来反算；深度是两张照片各自的估算值", 14, MUTED)
    alu = Frame.load("aluminium", args.data)
    usable_alu, maps_alu = heat_maps("aluminium", alu, args.work, "rgb")
    found = candidates(alu, np.mean([h for _, h in maps_alu], 0), usable_alu)
    at = relief_panel(alu, height_map(alu), (1640, 830, 2290, 2130), 645, 650, 318)
    for i, (px, py, _) in enumerate(found[:2], 1):
        x, y = at(px, py)
        ring(x, y, 18, "#ffffff", 2)
        text(x - 24, y, f"疑似 · 第{i}", 13, "#ffffff", "rm", halo=True)
    text(645, 976, "铝板，没人标过坑", 14, MUTED)
    text(645, 995, "2 处疑似，要摸实物确认", 14, MUTED)

    # ---- 下排右：各方法对比 ----
    text(870, 618, "找全 3 个坑要看几个候选（越少越好）", 18)
    y = 654
    for name, title in (("steel_a", "旧照片（调方法时用过）"), ("steel_b", "没见过的照片")):
        base = baseline_candidates(name, args.data)
        f = Frame.load(name, args.data)
        use, hm = heat_maps(name, f, args.work, "rgb")
        rows = [("现有算法", needed(ranks_of_pits(base, FRAMES[name]["pits"]))),
                ("现有算法，去掉贴边", needed(ranks_of_pits([c for c in base if c[3] >= EDGE_LIMIT], FRAMES[name]["pits"]))),
                ("第一版 AI", VERSION1[name]),
                ("新 AI", needed(ranks_of_pits(candidates(f, np.mean([m for _, m in hm], 0), use), FRAMES[name]["pits"])))]
        text(870, y, title, 15, MUTED)
        for i, (label, value) in enumerate(rows):
            top = y + 27 + i * 29
            text(1012, top + 9, label, 14, INK, "rm")
            draw.rounded_rectangle([1022 * S, top * S, (1022 + value * 17) * S, (top + 18) * S], radius=4 * S,
                                   fill=BLUE if label == "新 AI" else GRAY, corners=(False, True, True, False))
            text(1022 + value * 17 + 8, top + 9, str(value), 15, INK, "lm")
        y += 170
    draw.line([30 * S, 1022 * S, 1330 * S, 1022 * S], fill="#e3e5e8", width=S)
    text(30, 1032, "两张照片里是同一块钢板上的同 3 个坑，不能当作检出率。深度按相机离板 460 mm 粗估，还没有用实测校准。", 14, "#a33a2a")
    path = Path(args.out) / "第二版对比.png"
    canvas.save(path, optimize=True)
    print("已保存", path, "排名", rank_old, rank_new)


if __name__ == "__main__":
    main()
