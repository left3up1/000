"""原理检验七：同样的仿真小坑，为什么在铝板照片上查出的比例低。

一、按当地光照背景变化的快慢，把坑分成三档，看是不是越平缓越难查，三张照片又各占多少；
二、报警线改由铝板照片自己定（没有坑的地方最多 1 处误报）；
三、用铝板照片造样本重新训练，给哪一份打分，就用没见过那一份的模型。
先跑 train_fine.py。四核机器上约 3 分钟。
"""
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

import fine
from evaluate_fine import alarm_from, caught, judge, load_models, press_all
from frames import FRAMES
from physics import contrast_and_slope
from train_fine import SEEDS, VISIBLE, SmallPits, fit, folds, label_of

PHOTOS = {"steel_a": "旧照片", "steel_b": "没见过的照片", "aluminium": "铝板照片"}
LIKELY = [(2086, 1882)]  # 铝板上很可能是真坑的位置，不参与训练，也不算误报
OLD_LINE = 0.803         # 旧照片定的小坑报警线
TURNS, EACH, MADE = 4, 16, 12
STEPS = ((0, 1.5, "平缓"), (1.5, 2.5, "中等"), (2.5, np.inf, "快"))  # 光照背景每毫米变化百分之几


@lru_cache(None)
def load(name, folder):
    if name == "aluminium":
        FRAMES[name]["pits"] = LIKELY
    return fine.load(name, folder)


@lru_cache(None)
def steepness(name, folder):
    """每个位置上，变化最快的那种颜色每毫米变百分之几。"""
    frame = load(name, folder)
    _, g = contrast_and_slope(frame, frame.light)
    return np.hypot(g[:, 0], g[:, 1]).max(0) / frame.cell_mm * 100


def own_judge(frame, points, x, own):
    """铝板自己训练的模型，交叉验证打分。"""
    score = np.zeros(len(points))
    for seed, quarter in enumerate(own):
        part = folds(frame, points, seed)
        for k in range(4):
            if (part == k).any():
                score[part == k] += quarter[k].predict_proba(x[part == k])[:, 1] / len(own)
    return score


def exam(job):
    """turn 为 None 时返回没有坑处定出的报警线，否则返回每个坑的 (深度, 光照变化, 在各条报警线下查没查出)。"""
    folder, name, turn, steel, own, lines = job
    frame = load(name, folder)
    light, pits = (frame.light, []) if turn is None else press_all(frame, name, np.random.default_rng(900 + turn), EACH)
    points, _, x = fine.scan(frame, light)
    scores = {"钢板": judge(name, frame, points, x, steel)}
    if own is not None:
        scores["铝板"] = own_judge(frame, points, x, own)
    if turn is None:
        clear = fine.away_from_known(frame, name)[points[:, 1], points[:, 0]]
        return {g: alarm_from(s[clear]) for g, s in scores.items()}
    fast = steepness(name, folder)
    return [(p[3], float(fast[int(round(p[1])), int(round(p[0]))]), [caught(points, scores[g], line, p, frame.cell_mm) for g, line in lines]) for p in pits]


def make(job):
    folder, number = job
    frame = load("aluminium", folder)
    return SmallPits(frame, "aluminium").make(np.random.default_rng(5000 + number))


def learn(job):
    folder, seed, points, x, label = job
    part = folds(load("aluminium", folder), points, seed)
    return [fit(x[part != k], label[part != k], seed) for k in range(4)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data")
    parser.add_argument("--work", default="work")
    parser.add_argument("--out", default="results/principle")
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    args = parser.parse_args()
    steel, rows = load_models(args.work), []
    with ProcessPoolExecutor(args.jobs) as pool:
        made = list(pool.map(make, [(args.data, n) for n in range(MADE)]))
        points, x, near, away = (np.concatenate([m[k] for m in made]) for k in range(4))
        label = label_of(near, away, VISIBLE)
        own = list(pool.map(learn, [(args.data, s, points, x, label) for s in range(SEEDS)]))
        line = pool.submit(exam, (args.data, "aluminium", None, steel, own, None)).result()
        plan = {n: [("钢板", OLD_LINE)] for n in PHOTOS}
        plan["aluminium"] += [("钢板", line["钢板"]), ("铝板", line["铝板"])]
        jobs = [(args.data, n, t, steel, own if n == "aluminium" else None, plan[n]) for n in PHOTOS for t in range(TURNS)]
        found = list(pool.map(exam, jobs))
    for n in PHOTOS:
        pits = [p for job, part in zip(jobs, found) if job[1] == n for p in part if p[0] >= 0.05]
        for low, high, word in STEPS:
            mine = [p[2][0] for p in pits if low <= p[1] < high]
            rows.append([PHOTOS[n], f"光照变化{word}", "旧照片定的报警线", "钢板样本", sum(mine), len(mine)])
        for k, (group, value) in enumerate(plan[n]):
            hit = [p[2][k] for p in pits]
            rows.append([PHOTOS[n], "全部", f"{value:.3f}", f"{group}样本", sum(hit), len(hit)])
    for r in rows:
        print("，".join(str(v) for v in r), f"{r[4] / max(r[5], 1):.0%}")
    share = {n: np.array([r[5] for r in rows if r[0] == PHOTOS[n] and r[1] != "全部"], float) for n in PHOTOS}
    rate = np.array([r[4] / max(r[5], 1) for r in rows if r[0] == PHOTOS["aluminium"] and r[1] != "全部"])
    known = share["aluminium"] > 0  # 铝板照片上一个坑也没有的那一档，不知道查出率，不算进来
    print(f"铝板照片如果和没见过的钢板照片一样，光照平缓的地方那么少，会查出 {(share['steel_b'][known] / share['steel_b'][known].sum() * rate[known]).sum():.0%}")
    path = Path(args.out) / "aluminium.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["照片", "哪些坑（深0.05mm以上）", "报警线", "训练用", "查出", "总数"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
