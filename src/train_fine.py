"""训练细网格的 AI，专查小坑。只用旧照片 steel_a 和仿真小坑，steel_b 和铝板完全不用。

第一步造样本：python src/train_fine.py --make 0 1 2 3 4 5   （每张约 15 秒，可以分几个进程同时跑）
第二步训练：  python src/train_fine.py --fit
"""
import argparse
import os
import pickle
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

import fine
from frames import blur
from measure import EFFECTIVE_MM
from physics import contrast_and_slope
from train import between

SEEDS = 4
VISIBLE = 4.0  # 坑的明暗变化至少是周围噪声的几倍才算坑


class SmallPits:
    def __init__(self, frame, name):
        self.frame = frame
        self.away = fine.away_from_known(frame, name)
        r, _ = contrast_and_slope(frame, frame.light)
        self.texture = np.stack([np.sqrt(blur((a - blur(a, 3)) ** 2, 12)) for a in r]).min(0) + 1e-3
        self.spots = np.argwhere(frame.usable & (frame.to_edge >= 12) & self.away)

    def pick(self, rng):
        y, x = self.spots[rng.integers(len(self.spots))]
        return x + rng.uniform(-0.5, 0.5), y + rng.uniform(-0.5, 0.5)

    def patch(self, x, y, half):
        ya, yb, xa, xb = int(y) - half, int(y) + half + 1, int(x) - half, int(x) + half + 1
        if ya < 0 or xa < 0 or yb > self.frame.h or xb > self.frame.w:
            return None
        gy, gx = np.mgrid[ya:yb, xa:xb].astype(float)
        return np.s_[:, ya:yb, xa:xb], gx - x, gy - y, gx, gy

    def dust(self, light, rng):
        """灰尘和小污点：颜色一起变，没有坡度。"""
        x, y = self.pick(rng)
        size, stretch, angle = between(rng, 0.45, 2.5), np.exp(rng.uniform(0, 0.8)), rng.uniform(0, np.pi)
        found = self.patch(x, y, int(4 * size * stretch) + 2)
        if found is None:
            return
        part, dx, dy, _, _ = found
        a, b = dx * np.cos(angle) + dy * np.sin(angle), -dx * np.sin(angle) + dy * np.cos(angle)
        shape = np.exp(-0.5 * ((a / stretch) ** 2 + (b * stretch) ** 2) / size ** 2)
        level = rng.choice([-1, 1], p=[0.7, 0.3]) * between(rng, 0.05, 0.8)
        light[part] *= np.exp(shape[None] * (level * (1 + rng.normal(0, 0.12, 3)))[:, None, None])

    def line(self, light, rng):
        """毛丝、笔迹和细划痕：一半只变反光，一半是有坡度的划槽。"""
        x, y = self.pick(rng)
        length, width, angle, bend = between(rng, 3, 45), rng.uniform(0.4, 1.6), rng.uniform(0, np.pi), rng.normal(0, 0.006)
        found = self.patch(x, y, int(length) + 6)
        if found is None:
            return
        part, dx, dy, gx, gy = found
        a, b = dx * np.cos(angle) + dy * np.sin(angle), -dx * np.sin(angle) + dy * np.cos(angle)
        b = b - bend * a * a
        fade = 1 / (1 + np.exp(np.clip((np.abs(a) - length) * 1.5, -50, 50)))
        if rng.random() < 0.5:
            level = rng.choice([-1, 1], p=[0.6, 0.4]) * between(rng, 0.05, 0.7)
            levels = np.full(3, level) * (1 + rng.normal(0, 0.15, 3)) if rng.random() < 0.7 else level * rng.uniform(0.1, 1.2, 3)
            light[part] *= np.exp((np.exp(-0.5 * (b / width) ** 2) * fade)[None] * levels[:, None, None])
            return
        tilt = rng.choice([-1, 1]) * between(rng, 0.01, 0.2) * b / width * np.exp(0.5 - 0.5 * (b / width) ** 2) * fade
        push = tilt * EFFECTIVE_MM / self.frame.cell_mm
        where = [gy + push * np.cos(angle), gx - push * np.sin(angle)]
        for k in range(3):
            now = fine.ndi.map_coordinates(self.frame.field[k], where, order=1, mode="nearest")
            light[part][k] *= blur(np.clip(now / np.maximum(self.frame.field[k][part[1:]], 0.5), 0.1, 8), fine.LENS_BLUR)

    def make(self, rng, pits=120, bumps=40):
        """一张仿真图：可疑点、特征和标签（1 坑，0 不是，-1 不参与训练）。"""
        light, marks = self.frame.light.copy(), []
        for _ in range(rng.integers(50, 110)):
            self.dust(light, rng)
        for _ in range(rng.integers(25, 50)):
            self.line(light, rng)
        for i in range(6000):
            if len(marks) >= pits + bumps:
                break
            x, y = self.pick(rng)
            width, depth = between(rng, 0.5, 3.6), between(rng, 0.008, 0.12)
            if any(np.hypot(x - a, y - b) < 2.2 * (width + w) / self.frame.cell_mm + 6 for a, b, w, _, _ in marks):
                continue
            if depth / width > 0.16:  # 太陡的压不出来
                continue
            bump = len(marks) >= pits
            mark, reach = fine.soft_mark(width, depth, rng.uniform(2, 5), rng.uniform(0, 0.3) if rng.random() < 0.5 else 0.0)
            change = fine.press(self.frame, light, x, y, mark, reach, bump, np.exp(rng.uniform(-0.2, 0.2)), rng.uniform(0, np.pi))
            if change:
                marks.append((x, y, width, bump, change / self.texture[int(y), int(x)]))
        light = fine.expose(self.frame, light)
        points, _, x = fine.scan(self.frame, light)
        near = np.full((len(points), 3), np.nan)  # 离最近的坑多远（格）、那个坑多宽（格）、有多明显
        for px, py, width, bump, seen in marks:
            if bump:
                continue
            dist = np.hypot(points[:, 0] - px, points[:, 1] - py)
            closer = ~(dist >= near[:, 0])
            near[closer] = np.stack([dist[closer], np.full(closer.sum(), width / self.frame.cell_mm), np.full(closer.sum(), seen)], 1)
        return points, x, near, self.away[points[:, 1], points[:, 0]]


def label_of(near, away, visible=VISIBLE):
    """1 是坑，0 不是，-1 不参与训练。明暗变化不到噪声的 visible 倍的坑和噪声分不开，不拿来教 AI。"""
    dist, wide, seen = near.T
    label = np.where(dist <= np.maximum(3, 1.3 * wide), -1, 0).astype(np.int8)
    label[(dist <= np.maximum(1.5, 0.35 * wide)) & (seen >= visible)] = 1
    label[~away] = -1
    return label


def folds(frame, points, seed):
    row, col = np.minimum(points[:, 1] * 4 // frame.h, 3), np.minimum(points[:, 0] * 4 // frame.w, 3)
    return (row + col + seed) % 4


def fit(x, label, seed):
    rng = np.random.default_rng(seed)
    keep = np.where((label == 1) | (label == 0))[0]
    keep = rng.choice(keep, len(keep))  # 自助抽样，让几个模型有差别
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=20,
                                           l2_regularization=1.0, random_state=seed)
    return model.fit(x[keep], label[keep])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data")
    parser.add_argument("--work", default="work")
    parser.add_argument("--make", type=int, nargs="+", help="造哪几号仿真图")
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--visible", type=float, default=VISIBLE)
    args = parser.parse_args()
    frame, work = fine.load("steel_a", args.data), Path(args.work) / "fine"
    work.mkdir(parents=True, exist_ok=True)
    for number in args.make or []:
        start = time.time()
        points, x, near, away = SmallPits(frame, "steel_a").make(np.random.default_rng(1000 + number))
        np.savez_compressed(work / f"made_{number}.npz", points=points, x=x, near=near, away=away)
        print(f"仿真图 {number}：可疑点 {len(points)}，{time.time() - start:.0f} 秒", flush=True)
    if args.fit:
        made = [np.load(f) for f in sorted(work.glob("made_*.npz"))]
        points, x, near, away = (np.concatenate([m[k] for m in made]) for k in ("points", "x", "near", "away"))
        label = label_of(near, away, args.visible)
        parts, whole = [], []
        for seed in range(SEEDS):  # parts[seed][k] 没见过旧照片的第 k 块，用来在旧照片上评估
            part = folds(frame, points, seed)
            parts.append([fit(x[part != k], label[part != k], seed) for k in range(4)])
            whole.append(fit(x, label, seed))
        with open(work / "models.pkl", "wb") as f:
            pickle.dump(dict(parts=parts, whole=whole), f)
        print(f"样本：坑 {(label == 1).sum()}，反例 {(label == 0).sum()}")


if __name__ == "__main__":
    main()
