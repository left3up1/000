"""坡度考试：往没见过的照片里放坡度已知的仿真坑，看坑壁要多陡才能查出一半。越小越好。

  python src/slope_exam.py colours    换不同的颜色组合，各自重新训练
  python src/slope_exam.py evidence   去掉某一类依据，或把训练样本的光照方向改成随机

训练只用旧照片。为了公平，每组的报警线都按同一条规则定：没有坑的地方最多 1 处误报。
"""
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy.optimize import minimize

import train
from evaluate_fine import alarm_from
from frames import FRAMES, Frame, blur, find_peaks, needed, ranks_of_pits
from measure import EFFECTIVE_MM
from physics import dent_shift, features, relight
from train import GUARD, Simulator

SEEDS, CHUNKS, MAPS = 4, 4, 7   # 训练几个模型；考试分几份，每份放几轮坑
WIDTHS, SLOPES = (5, 15), (2, 30)  # 坑的宽度（mm）和坡度（mrad）的范围
# features() 每个尺度 21 列，再加 7 列光照条件；按用途分类
KIND = np.array((["方向"] * 9 + ["斑点和反光"] * 5 + ["方向"] + ["汇聚"] * 3 + ["斑点和反光"] + ["形状"] * 2) * 4 + ["光照条件"] * 7)
VARIANTS = ["全部依据", "去掉方向", "去掉汇聚", "去掉斑点和反光", "去掉形状", "去掉光照条件", "只用方向", "样本光向随机"]


@lru_cache(None)
def load(name, folder):
    return Frame.load(name, folder)


def pit_cells(frame, name):
    return np.array([frame.to_cell(p) for p in FRAMES[name]["pits"]])


def quarters(frame, seed):
    """把照片分成 4 份，给哪一份打分就用没见过它的模型。"""
    row, col = (np.minimum(np.arange(n) * 4 // n, 3) for n in (frame.h, frame.w))
    return (row[:, None] + col[None, :] + seed) % 4


class RandomLight(Simulator):
    """对照：坑还是那些坑，但每种颜色朝哪边变亮是随机的，不按光照背景算。"""

    def make(self, rng, count=26):
        placed, turns = [], np.random.default_rng(int(rng.integers(1 << 31)))
        shift_of, light_of = train.dent_shift, train.relight

        def one(*a, **k):
            field = np.stack(shift_of(*a, **k))
            placed.append((field, turns.uniform(0, 2 * np.pi, 3)))
            return field

        def render(frame, light, shift):
            if light is frame.field:  # 这一步只用来判断坑看不看得见
                return light_of(frame, light, shift)
            rest = np.array(shift) - sum(f for f, _ in placed)
            layers = []
            for c in range(3):
                field = rest.copy()
                for f, turn in placed:
                    co, si = np.cos(turn[c]), np.sin(turn[c])
                    field += np.stack([co * f[0] - si * f[1], si * f[0] + co * f[1]])
                layers.append(light_of(frame, light, field)[c])
            return np.stack(layers)

        train.dent_shift, train.relight = one, render
        try:
            return super().make(rng, count)
        finally:
            train.dent_shift, train.relight = shift_of, light_of


def columns(variant):
    if variant == "只用方向":
        return KIND == "方向"
    return KIND != variant.removeprefix("去掉")


def learn(job):
    """用旧照片训练一个种子。split 为真时，返回 4 个各自没见过一份照片的模型；否则按 variants 各返回一个。"""
    folder, channels, seed, split, variants = job
    frame, rng = load("steel_a", folder), np.random.default_rng(seed)
    kind = RandomLight if variants == ["样本光向随机"] else Simulator
    sim = kind(frame, FRAMES["steel_a"]["pits"], channels)
    samples = [(features(frame, light, channels), label) for light, label in [sim.make(rng) for _ in range(14)]]
    area = sim.usable & sim.away
    if split:
        part = quarters(frame, seed)
        return [sim.fit(np.random.default_rng(seed), samples, area & (part != k), seed) for k in range(4)]
    return {v: sim.fit(np.random.default_rng(seed), [(x[..., columns(v)], y) for x, y in samples] if variants != [""] else samples, area, seed)
            for v in variants}


def heat_map(frame, x, usable, models, split):
    """几个种子的平均热力图。"""
    heat = np.zeros((frame.h, frame.w))
    for seed, model in enumerate(models):
        if split:
            part = quarters(frame, seed)
            for k in range(4):
                here = usable & (part == k)
                heat[here] += model[k].predict_proba(x[here])[:, 1]
        else:
            heat[usable] += model.predict_proba(x[usable])[:, 1]
    return blur((heat / len(models)).astype(np.float32), 0.8) * usable


def examine(job):
    """放坑、打分。chunk 为 None 时只看原照片，返回没有坑处的高分和真坑的名次；否则返回每个坑的 (坡度, 各组的分数)。"""
    folder, channels, groups, chunk = job
    frame, pits = load("steel_b", folder), pit_cells(load("steel_b", folder), "steel_b")
    usable = frame.lit[list(channels)].any(0)
    clear = np.min([np.hypot(frame.gx - x, frame.gy - y) for x, y in pits], 0) > GUARD

    def score(light):
        found = features(frame, light, channels)
        return {g: heat_map(frame, found[..., cols] if cols is not None else found, usable, models, False) for g, (cols, models) in groups.items()}

    if chunk is None:
        out = {}
        for g, heat in score(frame.light).items():
            high = [s for _, _, s in find_peaks(np.where(clear, heat, 0), clear & usable)][:5]
            found = [(*frame.to_raw(x, y), s) for x, y, s in find_peaks(heat, usable)]
            out[g] = [alarm_from(np.array(high + [0.0, 0.0])), needed(ranks_of_pits(found, FRAMES["steel_b"]["pits"]))]
        return out
    rng, rows, spots = np.random.default_rng(300 + chunk), [], np.argwhere(clear & usable & (frame.to_edge >= 6))
    for _ in range(MAPS):
        light, placed = place(frame, pits, spots, rng)
        heats = score(light)
        for cx, cy, _, slope in placed:
            rows.append((slope, {g: top_near(h, cx, cy) for g, h in heats.items()}))
    return rows


def place(frame, pits, spots, rng, count=12):
    """在随机位置放坑，返回亮度图和坑的清单 (x, y, 宽度, 坡度)。"""
    shift, placed = np.zeros((2, frame.h, frame.w), np.float32), []
    for _ in range(500):
        if len(placed) >= count:
            break
        cy, cx = spots[rng.integers(len(spots))]
        width, slope = rng.uniform(*WIDTHS), np.exp(rng.uniform(*np.log(SLOPES)))
        size = width / 2.355 / frame.cell_mm
        if any(np.hypot(cx - a, cy - b) < 4 * (size + w / 2.355 / frame.cell_mm) + 3 for a, b, w, _ in placed):
            continue
        if np.hypot(*(np.array([cx, cy]) - pits).T).min() < GUARD + 3 * size:
            continue
        shift += np.stack(dent_shift(frame, cx, cy, size, slope / 1000 * EFFECTIVE_MM / frame.cell_mm))
        placed.append((int(cx), int(cy), float(width), float(slope)))
    return np.where(frame.lit, relight(frame, frame.light, shift), 0), placed


def top_near(heat, x, y):
    return float(heat[max(0, y - 3):y + 4, max(0, x - 3):x + 4].max())


def half_slope(slope, hit, rounds=200):
    """查出一半、查出八成所需的坡度，以及前者的 90% 区间。"""
    x, hit = np.log(slope), np.asarray(hit)

    def fit(i):
        def miss(p):
            rate = np.clip(1 / (1 + np.exp(-p[1] * (x[i] - p[0]))), 1e-9, 1 - 1e-9)
            return -np.sum(np.where(hit[i], np.log(rate), np.log(1 - rate)))
        return min((minimize(miss, [1.8, k], method="Nelder-Mead") for k in (1.5, 3)), key=lambda r: r.fun).x

    best, rng = fit(slice(None)), np.random.default_rng(0)
    spread = [fit(rng.integers(len(x), size=len(x)))[0] for _ in range(rounds)]
    return np.exp([best[0], *np.percentile(spread, [5, 95]), best[0] + np.log(4) / best[1]])


def report(pool, folder, channels, groups):
    """考一次，返回每组的成绩。"""
    base = pool.submit(examine, (folder, channels, groups, None))
    parts = [pool.submit(examine, (folder, channels, groups, k)) for k in range(CHUNKS)]
    rows, base, out = [r for p in parts for r in p.result()], base.result(), []
    for g in groups:
        alarm, rank = base[g]
        hit = [v[g] >= alarm for _, v in rows]
        values = [round(float(v), 1) if v <= SLOPES[1] else f"{SLOPES[1]}以上" for v in half_slope(np.array([s for s, _ in rows]), hit)]
        out.append([g, *values, f"{np.mean(hit):.0%}", len(hit), round(alarm, 2), rank or "没找全"])
        print("  ".join(str(v) for v in out[-1]), flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("exam", choices=["colours", "evidence"])
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="results/principle")
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    args = parser.parse_args()
    rows = []
    with ProcessPoolExecutor(args.jobs) as pool:
        if args.exam == "evidence":
            made = [{} for _ in range(SEEDS)]
            for variants in (VARIANTS[:-1], VARIANTS[-1:]):
                for seed, found in enumerate(pool.map(learn, [(args.data, (0, 1, 2), s, False, variants) for s in range(SEEDS)])):
                    made[seed].update(found)
            rows = report(pool, args.data, (0, 1, 2), {v: (columns(v), [m[v] for m in made]) for v in VARIANTS})
        else:
            for channels in [(0, 1, 2), (0, 1), (0, 2), (1, 2), (0,), (1,), (2,)]:
                models = [m[""] for m in pool.map(learn, [(args.data, channels, s, False, [""]) for s in range(SEEDS)])]
                rows += report(pool, args.data, channels, {"".join("红绿蓝"[c] for c in channels): (None, models)})
    path = Path(args.out) / f"slope_{args.exam}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["组别", "查出一半_mrad", "90%区间下限", "90%区间上限", "查出八成_mrad", "查出比例", "坑数", "报警线", "找全真坑要看几个"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
