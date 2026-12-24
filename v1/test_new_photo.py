"""把第一版 AI（光照方向随机）放到没见过的照片 steel_b 上，和第二版比较。用法：python v1/test_new_photo.py --data data"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
from scipy import ndimage as ndi
from sklearn.ensemble import HistGradientBoostingClassifier

import common
import train_probe as probe

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))
from frames import FRAMES, find_file, needed, outline_mask, ranks_of_pits, read_raw


def board_of(name, folder):
    info = FRAMES[name]
    planes, clipped = read_raw(find_file(folder, info["file"]), info["bits"])
    plate = outline_mask(info["outline"], info["size"])
    yy, xx = np.where(plate)
    x0, x1 = max(0, xx.min() - 12), min(plate.shape[1], xx.max() + 13)
    y0, y1 = max(0, yy.min() - 12), min(plate.shape[0], yy.max() + 13)
    part = np.s_[y0:y1, x0:x1]
    inside = ndi.binary_erosion(plate[part], iterations=8)
    valid = np.array([inside & ~ndi.binary_dilation(c[part], iterations=2) & (p[part] >= 5) & (ndi.gaussian_filter(p[part], 12) >= 12)
                      for p, c in zip(planes, clipped)])
    return common.Board(planes[:, y0:y1, x0:x1], valid, plate[part], int(x0), int(y0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    args = parser.parse_args()
    old, new = board_of("steel_a", args.data), board_of("steel_b", args.data)
    learn, test, pits = probe.Scene(old, "rgb"), probe.Scene(new, "rgb"), FRAMES["steel_b"]["pits"]
    x_new, heats = test.features(test.rel), []

    def ranks(heat):
        return ranks_of_pits(probe.to_raw(probe.find_peaks(ndi.gaussian_filter(heat, 0.8) * test.use, test.use), new), pits)

    for seed in args.seeds:
        rng, xs, ys = np.random.default_rng(seed), [], []
        for _ in range(16):
            maps, label = learn.synthesize(rng, False)
            x, area = learn.features(maps), learn.use & learn.away
            pos, neg = area & (label == 1), np.argwhere(area & (label == 0))
            neg = neg[rng.choice(len(neg), 1500, replace=False)]
            xs += [x[pos], x[neg[:, 0], neg[:, 1]]]
            ys += [np.ones(pos.sum()), np.zeros(len(neg))]
        model = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_leaf_nodes=15, min_samples_leaf=40,
                                               l2_regularization=1.0, random_state=seed).fit(np.concatenate(xs), np.concatenate(ys))
        heat = np.zeros((test.h, test.w), np.float32)
        heat[test.use] = model.predict_proba(x_new[test.use])[:, 1]
        heats.append(heat)
        print("种子", seed, ranks(heat), flush=True)
    mean = ranks(np.mean(heats, 0))
    print("平均后三个坑的排名", mean, "找全要看", needed(mean))


if __name__ == "__main__":
    main()
