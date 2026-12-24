"""把三种颜色的明暗反算成板面起伏图（伪三维图）。

每个位置先由三种颜色解出倾斜方向和大小，再积分成高低。只反映相对起伏，光斑边缘处会留下一些假条纹。
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from frames import FRAMES, Frame, blur, carry
from physics import contrast_and_slope


def _equations(frame):
    """三种颜色各给出一个方程：明暗 = 背景梯度 · 错位量。返回按噪声加权的正规方程。"""
    r, g = contrast_and_slope(frame, frame.light)
    lit = frame.lit.astype(np.float32)
    left, right = np.zeros((2, 2, frame.h, frame.w)), np.zeros((2, frame.h, frame.w))
    for c in range(3):
        noise2 = blur(r[c] ** 2 * lit[c], 12) / np.maximum(blur(lit[c], 12), 0.05) + 1e-6
        weight = lit[c] / noise2
        for i in range(2):
            right[i] += blur(weight * g[c, i] * r[c], 1.0)
            for j in range(2):
                left[i, j] += blur(weight * g[c, i] * g[c, j], 1.0)
    return left, right


def height_map(frame, others=()):
    """返回相对高度（无单位，负为凹），去掉了大范围的缓慢起伏。

    others 是同一块板在别的位置拍的照片，元素为 (Frame, carry() 的结果)，合起来解更准。
    """
    left, right = _equations(frame)
    for other, (where, angle, scale) in others:
        a, b = _equations(other)
        a = np.array([[ndi.map_coordinates(a[i, j], where, order=1) for j in range(2)] for i in range(2)])
        b = np.array([ndi.map_coordinates(b[i], where, order=1) for i in range(2)])
        turn = scale * np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])  # 梯度转回本图的方向
        left += np.einsum("ik,klyx,jl->ijyx", turn, a, turn)
        right += np.einsum("ik,kyx->iyx", turn, b)
    left, right = np.moveaxis(left, (0, 1), (2, 3)), np.moveaxis(right, 0, 2)
    damp = 0.15 * np.median(np.trace(left, axis1=2, axis2=3)[frame.usable])
    left[..., 0, 0] += damp
    left[..., 1, 1] += damp
    ok = frame.usable.astype(np.float32)
    shift = np.linalg.solve(left, right[..., None])[..., 0] * ok[..., None]
    spread = ndi.sobel(shift[..., 0], 1) / 8 + ndi.sobel(shift[..., 1], 0) / 8
    # 错位量正比于高度梯度的相反数，解泊松方程得到高度
    big = np.zeros((2 * frame.h, 2 * frame.w))
    big[:frame.h, :frame.w] = -spread
    ky, kx = np.meshgrid(*(2 * np.pi * np.fft.fftfreq(n) for n in big.shape), indexing="ij")
    k = 2 * np.cos(kx) + 2 * np.cos(ky) - 4
    k[0, 0] = 1
    spectrum = np.fft.fft2(big) / k
    spectrum[0, 0] = 0
    height = np.fft.ifft2(spectrum).real[:frame.h, :frame.w]
    height = np.where(frame.usable, height - blur(height * ok, 9) / np.maximum(blur(ok, 9), 0.05), 0)
    return height / np.percentile(np.abs(height[frame.usable]), 99.5)


def shade(frame, height, zoom=4, strength=5.0):
    """打上斜光，画成浮雕。看不清的区域为深灰。"""
    z = ndi.zoom(height, zoom, order=3)
    dy, dx = np.gradient(z)
    normal = np.stack([-strength * dx, -strength * dy, np.ones_like(z)], -1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    light = np.array([-0.6, -0.6, 0.55])
    tone = np.clip(normal @ (light / np.linalg.norm(light)), 0, 1)
    rgb = np.stack([tone * 0.95, tone * 0.98, tone], -1)
    rgb[ndi.zoom(frame.usable.astype(np.float32), zoom, order=0) == 0] = 0.12
    return Image.fromarray(np.uint8(np.clip(rgb, 0, 1) * 255))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--frame", choices=list(FRAMES), default="steel_b")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    frame = Frame.load(args.frame, args.data)
    path = Path(args.out) / f"relief_{args.frame}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    shade(frame, height_map(frame)).save(path)
    print("已保存", path)


if __name__ == "__main__":
    main()
