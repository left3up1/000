"""AI 初步验证：只用仿真凹坑训练，在真实钢板图上给每个位置打分。

钢板分成 4 份交叉验证：给哪一份打分，就不用哪一份训练；三个真凹坑周围也不参与训练。
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy import ndimage as ndi
from sklearn.ensemble import HistGradientBoostingClassifier

from common import CELL, PITS, load_board, masked_blur, ranks_of_pits

SCALES = (1.25, 2.0, 3.2, 5.0)  # 找坑的尺度，单位是工作网格
BACK_SIGMA = 8.0                # 照明背景的平滑尺度，单位是工作网格
PIT_GUARD = 14                  # 真坑周围这么多格不参与训练


class Scene:
    """一张钢板图在工作网格上的三色相对明暗，以及取特征、造仿真样本的方法。"""

    def __init__(self, board, mode):
        self.h, self.w = (n // CELL for n in board.roi.shape)
        rel, val = [], []
        for plane, valid in zip(board.planes, board.valid):
            fine, _ = masked_blur(plane, valid, 3)
            back, cover = masked_blur(plane, valid, BACK_SIGMA * CELL)
            ok = valid & (cover > 0.5)
            rel.append(self._shrink(np.where(ok, (fine - back) / np.maximum(back, 12), 0)))
            val.append(self._shrink(ok.astype(np.float32)) > 0.9)
        self.val = np.stack(val)
        self.rel = np.where(self.val, np.stack(rel).astype(np.float32), 0)
        self.channels = [1] if mode == "g" else [0, 1, 2]
        self.use = self.val[self.channels].any(0)
        self.gy, self.gx = np.mgrid[:self.h, :self.w].astype(np.float32)
        self.pits = (PITS / 2 - [board.x0, board.y0]) / CELL
        self.away = np.min([np.hypot(self.gx - x, self.gy - y) for x, y in self.pits], 0) > PIT_GUARD
        self.texture = np.stack([np.sqrt(ndi.gaussian_filter((r - ndi.gaussian_filter(r, 3)) ** 2, 6)) for r in self.rel])

    def _shrink(self, a):
        return a[:self.h * CELL, :self.w * CELL].reshape(self.h, CELL, self.w, CELL).mean((1, 3))

    def features(self, maps):
        """每个位置的多尺度特征：中心与四周的差、梯度、曲率、与周围起伏之比、颜色间梯度方向是否一致。"""
        out = []
        to_edge = ndi.distance_transform_edt(self.use)
        for s in SCALES:
            grads = []
            for k in self.channels:
                a, v = maps[k], self.val[k].astype(np.float32)
                smooth = ndi.gaussian_filter(a, s) / np.maximum(ndi.gaussian_filter(v, s), 0.2)
                dog = smooth - ndi.gaussian_filter(a, 2.5 * s) / np.maximum(ndi.gaussian_filter(v, 2.5 * s), 0.2)
                dx, dy = ndi.sobel(smooth, 1) / 8 * s, ndi.sobel(smooth, 0) / 8 * s
                dxx = ndi.gaussian_filter(smooth, 0.7, order=(0, 2)) * s ** 2
                dyy = ndi.gaussian_filter(smooth, 0.7, order=(2, 0)) * s ** 2
                dxy = ndi.gaussian_filter(smooth, 0.7, order=(1, 1)) * s ** 2
                mean, diff = (dxx + dyy) / 2, np.sqrt(((dxx - dyy) / 2) ** 2 + dxy ** 2)
                slope = np.hypot(dx, dy)
                around = np.sqrt(ndi.gaussian_filter(dog ** 2, 3 * s))
                out += [dog, slope, mean + diff, mean - diff, dog / (around + 0.01), slope / (around + 0.01)]
                grads.append((dx, dy, slope))
            for i in range(len(grads)):
                for j in range(i):
                    (ax, ay, am), (bx, by, bm) = grads[i], grads[j]
                    out.append((ax * bx + ay * by) / (am * bm + 1e-5))
        out += [self.texture[k] for k in self.channels]
        out += [ndi.gaussian_filter(self.val[k].astype(np.float32), 4) for k in self.channels]
        out.append(np.minimum(to_edge, 15))
        return np.stack(out, -1).astype(np.float32)

    def _rotated(self, cx, cy, angle):
        along = (self.gx - cx) * np.cos(angle) + (self.gy - cy) * np.sin(angle)
        across = -(self.gx - cx) * np.sin(angle) + (self.gy - cy) * np.cos(angle)
        return along, across

    def _add_bands(self, maps, spots, rng):
        """长条反光带，不是坑。"""
        for _ in range(rng.integers(6, 12)):
            cy, cx = spots[rng.integers(len(spots))]
            angle = rng.uniform(0, np.pi)
            width = np.exp(rng.uniform(np.log(1.2), np.log(6)))
            length = rng.uniform(5, 14) * width
            along, across = self._rotated(cx, cy, angle)
            shape = np.exp(-0.5 * (across / width) ** 2 - 0.5 * (along / length) ** 2)
            maps += shape[None] * rng.uniform(-0.25, 0.25, (3, 1, 1)).astype(np.float32)

    def _add_marks(self, maps, spots, rng):
        """划痕和污迹，不是坑。反光能力变化，三种颜色大多一起变暗或变亮。"""
        for _ in range(rng.integers(8, 14)):
            cy, cx = spots[rng.integers(len(spots))]
            angle, width = rng.uniform(0, np.pi), rng.uniform(0.6, 1.3)
            length, bend = rng.uniform(3, 14), rng.normal(0, 0.03)
            along, across = self._rotated(cx, cy, angle)
            across = across - bend * along * along
            shape = np.exp(-0.5 * (across / width) ** 2) * (1 / (1 + np.exp((np.abs(along) - length) * 2)))
            level = rng.choice([-1, 1], p=[0.75, 0.25]) * np.exp(rng.uniform(np.log(0.05), np.log(0.3)))
            if rng.random() < 0.7:
                levels = np.full(3, level) * (1 + rng.normal(0, 0.15, 3))
            else:
                levels = level * rng.uniform(0.1, 1.2, 3)
            maps += shape[None] * levels[:, None, None].astype(np.float32)
        for _ in range(rng.integers(6, 11)):
            cy, cx = spots[rng.integers(len(spots))]
            size, shape = np.exp(rng.uniform(np.log(1.25), np.log(5))), 0
            for _ in range(rng.integers(1, 4)):
                x, y = cx + rng.normal(0, 0.8 * size), cy + rng.normal(0, 0.8 * size)
                r2 = (self.gx - x) ** 2 + (self.gy - y) ** 2
                shape = np.maximum(shape, np.exp(-r2 / 2 / (size * rng.uniform(0.5, 1.1)) ** 2))
            level = rng.choice([-1, 1], p=[0.8, 0.2]) * np.exp(rng.uniform(np.log(0.04), np.log(0.2)))
            maps += (shape[None] * (level * (1 + rng.normal(0, 0.1, 3)))[:, None, None]).astype(np.float32)

    def synthesize(self, rng, marks):
        """在真实钢板背景上叠加仿真凹坑。返回明暗图和标签：1 坑，0 不是坑，-1 不参与训练。"""
        maps, label = self.rel.copy(), np.zeros((self.h, self.w), np.int8)
        spots, placed = np.argwhere(self.use & self.away), []
        self._add_bands(maps, spots, rng)
        if marks:
            self._add_marks(maps, spots, rng)
        for _ in range(300):
            if len(placed) >= 26:
                break
            cy, cx = spots[rng.integers(len(spots))] + rng.uniform(-0.5, 0.5, 2)
            size = np.exp(rng.uniform(np.log(1.25), np.log(6)))
            too_close = any(np.hypot(cx - x, cy - y) < 3 * (size + s) for x, y, s in placed)
            if too_close or np.hypot(*(np.array([cx, cy]) - self.pits).T).min() < PIT_GUARD + 3 * size:
                continue
            aspect, angle = np.exp(rng.uniform(-0.25, 0.25)), rng.uniform(0, np.pi)
            along, across = self._rotated(cx, cy, angle)
            along, across = along * aspect, across / aspect
            r2, wide2 = along ** 2 + across ** 2, size * size + BACK_SIGMA ** 2
            near, far = np.exp(-r2 / 2 / size ** 2), np.exp(-r2 / 2 / wide2)
            light = rng.uniform(0, 2 * np.pi) + rng.normal(0, 0.8, 3)          # 三种颜色的来光方向
            level = np.exp(rng.uniform(np.log(0.05), np.log(0.25))) * rng.uniform(0.4, 1, 3)
            mix = rng.uniform(-1, 1)                                            # 一明一暗 与 整体变暗变亮 的比例
            for k in range(3):
                tilt = along * np.cos(light[k]) + across * np.sin(light[k])
                sided = 1.65 * (tilt / size * near - size ** 3 * tilt / wide2 ** 2 * far)
                round_ = near - size ** 2 / wide2 * far
                maps[k] += level[k] * ((1 - abs(mix)) * sided + mix * round_)
            iy, ix = min(int(round(cy)), self.h - 1), min(int(round(cx)), self.w - 1)
            dist = np.hypot(self.gx - cx, self.gy - cy)
            label[(dist <= 2 * size) & (label == 0)] = -1
            if max(level[k] / max(self.texture[k][iy, ix], 1e-3) for k in self.channels) >= 1.5:  # 看得见的才算坑
                label[dist <= max(1.0, 0.45 * size)] = 1
            placed.append((cx, cy, size))
        return np.where(self.val, maps, 0), label


def find_peaks(heat, use, keep=60):
    peaks = (heat == ndi.maximum_filter(heat, size=9)) & use
    ys, xs = np.where(peaks)
    chosen = []
    for i in np.argsort(heat[ys, xs])[::-1]:
        if any(np.hypot(xs[i] - x, ys[i] - y) < 6.5 for x, y, _ in chosen):
            continue
        chosen.append((int(xs[i]), int(ys[i]), float(heat[ys[i], xs[i]])))
        if len(chosen) >= keep:
            break
    return chosen


def to_raw(peaks, board):
    return [(2 * (CELL * (x + 0.5) + board.x0), 2 * (CELL * (y + 0.5) + board.y0), s) for x, y, s in peaks]


def run(scene, seed, marks, maps_per_run=16):
    rng = np.random.default_rng(seed)
    rows = np.minimum((np.arange(scene.h) * 4) // scene.h, 3)
    cols = np.minimum((np.arange(scene.w) * 4) // scene.w, 3)
    fold = (rows[:, None] + cols[None, :] + seed) % 4
    train = [scene.synthesize(rng, marks) for _ in range(maps_per_run)]
    train_x = [scene.features(m) for m, _ in train]
    check_map, check_label = scene.synthesize(np.random.default_rng(10_000 + seed), marks)
    real_x, check_x = scene.features(scene.rel), scene.features(check_map)
    heat, check = np.zeros((scene.h, scene.w), np.float32), np.zeros((scene.h, scene.w), np.float32)
    for f in range(4):
        area, xs, ys = (fold != f) & scene.use & scene.away, [], []
        for (_, label), x in zip(train, train_x):
            pits, others = area & (label == 1), np.argwhere(area & (label == 0))
            others = others[rng.choice(len(others), min(1500, len(others)), replace=False)]
            xs += [x[pits], x[others[:, 0], others[:, 1]]]
            ys += [np.ones(pits.sum()), np.zeros(len(others))]
        model = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_leaf_nodes=15, min_samples_leaf=40,
                                               l2_regularization=1.0, random_state=seed)
        model.fit(np.concatenate(xs), np.concatenate(ys))
        held = (fold == f) & scene.use
        heat[held] = model.predict_proba(real_x[held])[:, 1]
        check[held] = model.predict_proba(check_x[held])[:, 1]
    scored = scene.use & scene.away & (check_label >= 0)
    truth = (check_label[scored] == 1)[np.argsort(-check[scored])]
    precision = np.cumsum(truth) / np.arange(1, len(truth) + 1)
    return heat, float((precision * truth).sum() / truth.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, help="BayerRG8 原始图")
    parser.add_argument("--mode", choices=["rgb", "g"], default="rgb", help="rgb 用三种颜色，g 只用绿色通道")
    parser.add_argument("--marks", action="store_true", help="训练时加入仿真的划痕和污迹")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--work", default="work", help="热力图等中间结果的文件夹")
    args = parser.parse_args()
    board = load_board(args.raw)
    scene = Scene(board, args.mode)
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    name = f"{args.mode}_{'marks' if args.marks else 'plain'}"
    for seed in args.seeds:
        start = time.time()
        heat, ap = run(scene, seed, args.marks)
        found = to_raw(find_peaks(ndi.gaussian_filter(heat, 0.8) * scene.use, scene.use), board)
        ranks = ranks_of_pits(found)
        np.savez_compressed(work / f"{name}_{seed}.npz", heat=heat, use=scene.use, ranks=[r or 0 for r in ranks], ap=ap)
        print(json.dumps({"设置": name, "种子": seed, "三个坑的排名": ranks, "仿真验证AP": round(ap, 3),
                          "秒": round(time.time() - start, 1)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
