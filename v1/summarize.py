"""汇总各次训练：results/runs.csv 是逐次结果，results/summary.csv 是 8 次平均后的结果。"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from common import load_board, ranks_of_pits
from train_probe import find_peaks, to_raw

SETTINGS = {
    "rgb_plain": "AI，多色光",
    "g_plain": "AI，只用绿色通道",
    "rgb_marks": "AI，多色光，训练时加入仿真的划痕和污迹",
    "g_marks": "AI，只用绿色通道，训练时加入仿真的划痕和污迹",
}


def average_candidates(work, name, board):
    """把同一设置的多次热力图取平均，再找候选。"""
    files = sorted(Path(work).glob(f"{name}_[0-9]*.npz"))
    if not files:
        return None, []
    runs = [np.load(f) for f in files]
    heat = np.mean([r["heat"] for r in runs], 0)
    found = to_raw(find_peaks(ndi.gaussian_filter(heat, 0.8), heat > 0), board)
    return found, [(int(f.stem.rsplit("_", 1)[1]), [int(v) for v in r["ranks"]], float(r["ap"])) for f, r in zip(files, runs)]


def needed(ranks):
    """找全三个坑要看几个候选；有坑没找到就返回空。"""
    return "" if any(not r for r in ranks) else max(ranks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, help="BayerRG8 原始图")
    parser.add_argument("--work", default="work")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    board, out = load_board(args.raw), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "runs.csv", "w", newline="", encoding="utf-8-sig") as f1, \
            open(out / "summary.csv", "w", newline="", encoding="utf-8-sig") as f2:
        runs, summary = csv.writer(f1), csv.writer(f2)
        runs.writerow(["设置", "种子", "坑1排名", "坑2排名", "坑3排名", "找全要看几个", "仿真验证AP"])
        summary.writerow(["设置", "坑1排名", "坑2排名", "坑3排名", "找全要看几个", "训练次数"])
        for name, label in SETTINGS.items():
            found, rows = average_candidates(args.work, name, board)
            if not rows:
                continue
            for seed, ranks, ap in rows:
                runs.writerow([label, seed, *[r or "" for r in ranks], needed(ranks), round(ap, 3)])
            ranks = ranks_of_pits(found)
            summary.writerow([label, *[r or "" for r in ranks], needed(ranks), len(rows)])
            print(label, ranks, "找全要看", needed(ranks), "个")


if __name__ == "__main__":
    main()
