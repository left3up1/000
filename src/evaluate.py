"""对比各方法找全 3 个坑要看几个候选。旧图 steel_a 用交叉验证，新图 steel_b 完全没参与训练和调参。"""
import argparse
import csv
import json
import pickle
from pathlib import Path

import numpy as np

from baseline import EDGE_LIMIT, baseline_candidates
from frames import FRAMES, Frame, blur, find_peaks, needed, ranks_of_pits
from physics import features, match, strongest
from train import CHANNELS, candidates, score_map


def load_models(work, mode):
    files = sorted(Path(work).glob(f"model_{mode}_*.pkl"))
    return [(int(f.stem.split("_")[-1]), pickle.loads(f.read_bytes())) for f in files]


def heat_maps(name, frame, work, mode):
    """每个种子一张热力图：旧图读交叉验证结果，新图用只在旧图上训练的模型打分。"""
    usable = frame.lit[list(CHANNELS[mode])].any(0)
    if name == "steel_a":
        files = sorted(Path(work).glob(f"crossfit_{mode}_*.npz"))
        return usable, [(int(f.stem.split("_")[-1]), np.load(f)["heat"]) for f in files]
    x = features(frame, frame.light, CHANNELS[mode])
    return usable, [(seed, score_map(model, x, usable)) for seed, model in load_models(work, mode)]


def weakest_and_strongest(found, ranks):
    """最弱的真坑和最强的误报各多少分。没找到的真坑不算在内，一个也没有时按 0 分。"""
    real = [found[r - 1][2] for r in ranks if r]
    false = [c[2] for i, c in enumerate(found, 1) if i not in ranks]
    return min(real, default=0.0), max(false, default=0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--work", default="work")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table, runs, alarm = [], [], None
    for name in ("steel_a", "steel_b"):
        frame, pits = Frame.load(name, args.data), FRAMES[name]["pits"]

        def add(method, found):
            ranks = ranks_of_pits(found, pits)
            table.append([name, method, *[r or "" for r in ranks], needed(ranks) or ""])
            print(name, method, ranks)

        old = baseline_candidates(name, args.data)
        add("现有算法", old)
        add("现有算法，去掉贴边候选", [c for c in old if c[3] >= EDGE_LIMIT])
        _, _, scales, _ = match(frame, frame.light)
        usable = frame.usable & (frame.to_edge >= 2)
        plain = find_peaks(np.where(usable, strongest(scales), -9), usable)
        add("只看物理规律，不训练", [(*frame.to_raw(x, y), s) for x, y, s in plain])
        for mode, label in (("rgb", "新 AI，三种颜色"), ("g", "新 AI，只用绿色")):
            usable, maps = heat_maps(name, frame, args.work, mode)
            if not maps:
                continue
            for seed, heat in maps:
                ranks = ranks_of_pits(candidates(frame, heat, usable), pits)
                runs.append([name, label, seed, *[r or "" for r in ranks], needed(ranks) or ""])
            found = candidates(frame, np.mean([h for _, h in maps], 0), usable)
            add(label, found)
            if mode == "rgb":
                ranks = ranks_of_pits(found, pits)
                worst, rest = weakest_and_strongest(found, ranks)
                if None in ranks:
                    print(f"  注意：有 {ranks.count(None)} 个真坑没找到，下面只按找到的算")
                if alarm is None:  # 报警线只由旧图决定：最弱的真坑和最强的误报的中点
                    alarm = round((worst + rest) / 2, 3)
                    (out / "alarm.json").write_text(json.dumps({"alarm": alarm}), encoding="utf-8")
                fired = [i for i, c in enumerate(found, 1) if c[2] >= alarm]
                print(f"  最弱的真坑 {worst:.2f}，最强的误报 {rest:.2f}；报警线 {alarm}：报警 {len(fired)} 个，"
                      f"其中真坑 {sum(r in fired for r in ranks)} 个")
    for path, head, rows in (("comparison.csv", ["照片", "方法", "坑1排名", "坑2排名", "坑3排名", "找全要看几个"], table),
                             ("runs.csv", ["照片", "方法", "种子", "坑1排名", "坑2排名", "坑3排名", "找全要看几个"], runs)):
        with open(out / path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(head)
            writer.writerows(rows)


if __name__ == "__main__":
    main()
