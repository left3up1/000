"""训练：按物理规律在旧图（steel_a）上造仿真凹坑，训练打分模型。真凹坑周围不参与训练，新图完全不用。

每个随机种子得到两样东西：
- 交叉验证的热力图：旧图分成 4 份，给哪一份打分就不用哪一份训练，用来在旧图上评估；
- 用整张旧图训练的模型：拿去测新图。
"""
import argparse
import json
import os
import pickle
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from frames import FRAMES, Frame, blur, find_peaks, ranks_of_pits
from physics import contrast_and_slope, dent_shift, features, relight

GUARD = 14  # 真坑周围这么多格不参与训练
CHANNELS = {"rgb": (0, 1, 2), "g": (1,)}


def between(rng, low, high):
    """在 low 和 high 之间按对数均匀取值。"""
    return np.exp(rng.uniform(np.log(low), np.log(high)))


class Simulator:
    def __init__(self, frame, pits, channels):
        self.frame, self.channels = frame, channels
        self.pits = np.array([frame.to_cell(p) for p in pits])
        self.away = np.min([np.hypot(frame.gx - x, frame.gy - y) for x, y in self.pits], 0) > GUARD
        self.usable = frame.lit[list(channels)].any(0)
        r, _ = contrast_and_slope(frame, frame.light)
        self.texture = np.stack([np.sqrt(blur((a - blur(a, 3)) ** 2, 6)) for a in r]) + 1e-3

    def _axes(self, cx, cy, angle):
        dx, dy = self.frame.gx - cx, self.frame.gy - cy
        return dx * np.cos(angle) + dy * np.sin(angle), -dx * np.sin(angle) + dy * np.cos(angle)

    def make(self, rng, count=26):
        """返回带仿真缺陷的亮度图和标签：1 是坑，0 不是坑，-1 不参与训练。"""
        f = self.frame
        shift = np.zeros((2, f.h, f.w), np.float32)
        paint = np.zeros((3, f.h, f.w), np.float32)
        label = np.zeros((f.h, f.w), np.int8)
        spots = np.argwhere(self.usable & self.away)
        for _ in range(rng.integers(3, 8)):  # 板面的长波浪：真有起伏，但不是坑
            cy, cx = spots[rng.integers(len(spots))]
            angle, width = rng.uniform(0, np.pi), between(rng, 1.2, 6)
            length = rng.uniform(5, 14) * width
            a, b = self._axes(cx, cy, angle)
            wave = np.exp(-0.5 * (b / width) ** 2 - 0.5 * (a / length) ** 2) * b / width * rng.choice([-1, 1]) * between(rng, 1, 8) * 1.65
            shift[0] += -wave * np.sin(angle)
            shift[1] += wave * np.cos(angle)
        for _ in range(rng.integers(8, 14)):  # 划痕、毛丝、笔迹
            cy, cx = spots[rng.integers(len(spots))]
            angle, width, length = rng.uniform(0, np.pi), rng.uniform(0.5, 1.2), rng.uniform(3, 14)
            a, b = self._axes(cx, cy, angle)
            b = b - rng.normal(0, 0.03) * a * a
            line = np.exp(-0.5 * (b / width) ** 2) / (1 + np.exp((np.abs(a) - length) * 2))
            level = rng.choice([-1, 1], p=[0.75, 0.25]) * between(rng, 0.05, 0.3)
            levels = np.full(3, level) * (1 + rng.normal(0, 0.15, 3)) if rng.random() < 0.7 else level * rng.uniform(0.1, 1.2, 3)
            paint += (line[None] * levels[:, None, None]).astype(np.float32)
        for _ in range(rng.integers(6, 11)):  # 污迹
            cy, cx = spots[rng.integers(len(spots))]
            size, blot = between(rng, 1.25, 5), 0
            for _ in range(rng.integers(1, 4)):
                x, y = cx + rng.normal(0, 0.8 * size), cy + rng.normal(0, 0.8 * size)
                blot = np.maximum(blot, np.exp(-((f.gx - x) ** 2 + (f.gy - y) ** 2) / 2 / (size * rng.uniform(0.5, 1.1)) ** 2))
            level = rng.choice([-1, 1], p=[0.8, 0.2]) * between(rng, 0.04, 0.2)
            paint += (blot[None] * (level * (1 + rng.normal(0, 0.1, 3)))[:, None, None]).astype(np.float32)
        placed = []
        for _ in range(300):  # 凹坑（标签 1）和凸包（反例）
            if len(placed) >= count:
                break
            cy, cx = spots[rng.integers(len(spots))] + rng.uniform(-0.5, 0.5, 2)
            size = between(rng, 1.25, 6)
            if any(np.hypot(cx - x, cy - y) < 3 * (size + s) for x, y, s, *_ in placed):
                continue
            if np.hypot(*(np.array([cx, cy]) - self.pits).T).min() < GUARD + 3 * size:
                continue
            reach = between(rng, 1.2, 12) * (1 if rng.random() < 0.75 else -1)
            one = dent_shift(f, cx, cy, size, reach, np.exp(rng.uniform(-0.25, 0.25)), rng.uniform(0, np.pi),
                             rng.uniform(0, 0.5) if rng.random() < 0.5 else 0.0)
            shift[0] += one[0]
            shift[1] += one[1]
            placed.append((cx, cy, size, reach, np.stack(one)))
        light = np.where(f.lit, relight(f, f.light, shift) * np.exp(paint), 0)
        for cx, cy, size, reach, one in placed:
            dist = np.hypot(f.gx - cx, f.gy - cy)
            near = dist <= 2 * size
            label[near & (label == 0)] = -1
            change = relight(f, f.field, one) / np.maximum(f.field, 0.5) - 1
            iy, ix = min(int(round(cy)), f.h - 1), min(int(round(cx)), f.w - 1)
            visible = max(np.abs(change[c])[near & f.lit[c]].max(initial=0) / self.texture[c][iy, ix] for c in self.channels)
            if reach > 0 and visible >= 1.5:  # 看得见的凹坑才算
                label[dist <= max(1.0, 0.45 * size)] = 1
        return light, label

    def fit(self, rng, samples, area, seed):
        xs, ys = [], []
        for x, label in samples:
            pits, others = area & (label == 1), np.argwhere(area & (label == 0))
            others = others[rng.choice(len(others), min(1500, len(others)), replace=False)]
            xs += [x[pits], x[others[:, 0], others[:, 1]]]
            ys += [np.ones(pits.sum()), np.zeros(len(others))]
        model = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_leaf_nodes=15, min_samples_leaf=40,
                                               l2_regularization=1.0, random_state=seed)
        return model.fit(np.concatenate(xs), np.concatenate(ys))


def score_map(model, x, usable):
    heat = np.zeros(usable.shape, np.float32)
    heat[usable] = model.predict_proba(x[usable])[:, 1]
    return heat


def candidates(frame, heat, usable):
    """热力图上的候选，按分数从高到低，元素为 (原图x, 原图y, 分数)。"""
    return [(*frame.to_raw(x, y), s) for x, y, s in find_peaks(blur(heat, 0.8) * usable, usable)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data", help="放原始图的文件夹")
    parser.add_argument("--work", default="work", help="放模型和热力图的文件夹")
    parser.add_argument("--mode", choices=["rgb", "g"], default="rgb", help="rgb 用三种颜色，g 只用绿色通道")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    args = parser.parse_args()
    frame, pits, channels = Frame.load("steel_a", args.data), FRAMES["steel_a"]["pits"], CHANNELS[args.mode]
    sim, work = Simulator(frame, pits, channels), Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    real = features(frame, frame.light, channels)
    rows, cols = (np.minimum((np.arange(n) * 4) // n, 3) for n in (frame.h, frame.w))
    for seed in args.seeds:
        start, rng = time.time(), np.random.default_rng(seed)
        made = [sim.make(rng) for _ in range(14)]
        samples = [(features(frame, light, channels), label) for light, label in made]
        part = (rows[:, None] + cols[None, :] + seed) % 4
        heat = np.zeros((frame.h, frame.w), np.float32)
        for k in range(4):
            model = sim.fit(rng, samples, (part != k) & sim.usable & sim.away, seed)
            held = (part == k) & sim.usable
            heat[held] = model.predict_proba(real[held])[:, 1]
        model = sim.fit(rng, samples, sim.usable & sim.away, seed)
        with open(work / f"model_{args.mode}_{seed}.pkl", "wb") as f:
            pickle.dump(model, f)
        np.savez_compressed(work / f"crossfit_{args.mode}_{seed}.npz", heat=heat)
        ranks = ranks_of_pits(candidates(frame, heat, sim.usable), pits)
        print(json.dumps({"通道": args.mode, "种子": seed, "旧图上三个坑的排名": ranks, "秒": round(time.time() - start, 1)},
                         ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
