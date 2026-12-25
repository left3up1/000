"""造合成照片。真实照片不公开，自动测试用它代替。

每张照片有红绿蓝三个光斑、板面纹理、灰尘和噪声，坑按“坑让光照背景错开一点”画进去，文件格式和真实的原始图一样。
也可以单独运行，造出和三张已登记照片同名的文件，用来把 README 里的步骤走一遍：

  python tests/fake_photos.py --out work/fake_data

跑脚本时用 --data 指到这个文件夹，--work 和 --out 也要换成别的文件夹，免得盖掉真实照片的模型和 results/ 里的正式结果。
合成照片只能说明代码跑得通，不能说明真实照片上查得准不准。
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fine import ball_mark
from frames import FRAMES, HEIGHT, MM_PER_PX, WIDTH, outline_mask
from measure import EFFECTIVE_MM


def paint(path, info, lights, dents, balls=(), dust=80, seed=0):
    """画一张原始图，位置都是原图像素。

    info 和 frames.py 的 FRAMES 一样，给出位数和钢板轮廓；lights 是红绿蓝光斑的 (x, y, 半径, 最亮, 最暗)；
    dents 是平滑的坑 (x, y, 半高宽 mm, 深度 mm)；balls 是钢球压的小坑 (x, y, 钢球直径 mm, 深度 mm)；dust 是灰尘的粒数。
    """
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:HEIGHT:2, :WIDTH:2].astype(np.float32) + 0.5
    ux, uy = np.zeros_like(x), np.zeros_like(x)
    slopes = [(cx, cy, lambda r, s=width / 2.355, d=depth: d / s ** 2 * r * np.exp(-r ** 2 / 2 / s ** 2), 2 * width) for cx, cy, width, depth in dents]
    slopes += [(cx, cy, *ball_mark(diameter, depth)) for cx, cy, diameter, depth in balls]
    for cx, cy, slope, reach in slopes:
        half = int(reach / MM_PER_PX) + 4
        part = np.s_[max(0, int(cy) - half) // 2:(int(cy) + half) // 2, max(0, int(cx) - half) // 2:(int(cx) + half) // 2]
        dx, dy = x[part] - cx, y[part] - cy
        r = np.maximum(np.hypot(dx, dy), 1e-3)
        pull = -EFFECTIVE_MM * slope(r * MM_PER_PX) / MM_PER_PX / r  # 错位量 = 等效距离 x 坡度，朝坑中心
        ux[part] += pull * dx
        uy[part] += pull * dy
    grain = 0
    for share, size in ((0.006, 3), (0.008, 10), (0.007, 24)):
        layer = ndi.gaussian_filter(rng.normal(size=x.shape).astype(np.float32), size)
        grain = grain + share * layer / layer.std()
    plate, planes = outline_mask(info["outline"], info["size"]), []
    spots = np.argwhere(plate)
    for cy, cx in spots[rng.integers(len(spots), size=dust)]:  # 灰尘在三种颜色里一起变暗，没有坡度
        part = np.s_[max(0, cy - 6):cy + 7, max(0, cx - 6):cx + 7]
        gy, gx = np.mgrid[part]
        grain[part] -= rng.uniform(0.1, 0.6) * np.exp(-((gx - cx) ** 2 + (gy - cy) ** 2) / 2 / rng.uniform(0.5, 1.5) ** 2)[:grain[part].shape[0], :grain[part].shape[1]]
    for cx, cy, size, bright, dark in lights:
        seen = dark + bright * np.exp(-((x + ux - cx) ** 2 + (y + uy - cy) ** 2) / 2 / size ** 2)
        planes.append(ndi.gaussian_filter(np.where(plate, seen * np.exp(grain), 6.0), 0.4))
    raw = np.zeros((HEIGHT, WIDTH), np.float32)
    raw[::2, ::2], raw[::2, 1::2], raw[1::2, ::2], raw[1::2, 1::2] = planes[0], planes[1], planes[1], planes[2]
    raw += rng.normal(size=raw.shape) * np.sqrt(np.maximum(raw, 1)) * 0.25
    if info["bits"] == 8:
        np.clip(np.round(raw), 0, 255).astype(np.uint8).tofile(path)
    else:
        np.clip(np.round(raw * 3855 / 255 + 240), 0, 4095).astype("<u2").tofile(path)


# 三张已登记照片的光斑和坑。坑的位置就用登记的位置，铝板上放在很可能是真坑的那处
LIGHTS = {"steel_a": [(1040, 1520, 660, 150, 18), (1600, 1120, 660, 170, 22), (2240, 1800, 660, 160, 16)],
          "steel_b": [(2360, 1760, 600, 150, 16), (1640, 1520, 600, 170, 20), (1120, 2200, 600, 150, 16)],
          "aluminium": [(1000, 1400, 660, 150, 18), (1640, 1900, 660, 170, 22), (2000, 1120, 660, 160, 16)]}
SIZES = [(10.0, 0.12), (12.0, 0.08), (10.5, 0.14)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="放到哪个文件夹。不要放进存真实照片的 data/")
    args = parser.parse_args()
    out = Path(args.out)
    taken = [info["file"] for info in FRAMES.values() if (out / info["file"]).exists()]
    if taken:
        parser.error(f"{out} 里已经有 {taken[0]}，不覆盖；请换一个空文件夹")
    out.mkdir(parents=True, exist_ok=True)
    for seed, (name, info) in enumerate(FRAMES.items()):
        dents = [(*pit, *size) for pit, size in zip(info["pits"] or [(2086, 1882)], SIZES)]
        paint(out / info["file"], info, LIGHTS[name], dents, seed=seed)
        print("已保存", out / info["file"])


if __name__ == "__main__":
    main()
