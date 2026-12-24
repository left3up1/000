"""原理检验六：只看照片，能不能事先算出哪里、多陡的坑查得出来。

信噪比 = 坑壁坡度 x 等效距离 x sqrt(三种颜色的 (光照梯度 / 板面噪声)^2 之和 / 2)。
光照梯度和板面噪声都从照片上直接量，和 AI 无关。往照片里放大小已知的仿真坑，看检出率是不是由它决定：
曲线只用旧照片拟合（AI 用交叉验证的），再直接预测没见过的照片和铝板照片（AI 用 train.py 训练好的）。
再看信噪比相同时，三种颜色的光照方向错得开的地方是不是更好查。
最后在每个真坑旁边压上同样大小的仿真坑，看 AI 给的分数和真坑像不像。
先跑 train.py 和 evaluate.py。四核机器上约 2 分钟。
"""
import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy.optimize import minimize

from check_colours import SIZE, sensitivity
from evaluate import load_models
from frames import FRAMES, Frame, blur, carry, find_file, read_raw
from measure import EFFECTIVE_MM, measure
from physics import contrast_and_slope, dent_shift, features, relight
from slope_exam import SEEDS, heat_map, learn, place, top_near
from train import GUARD

PHOTOS = {"steel_a": "旧照片", "steel_b": "没见过的照片", "aluminium": "铝板照片"}
LIKELY = [(2086, 1882)]  # 铝板上很可能是真坑的位置，仿真坑避开它
CHUNKS, MAPS, EACH = 6, 7, 14
BINS = (0, 2, 3, 4, 5, 6, 8, 11, 15, 1000)
APART = 60  # 三种颜色的光照方向最多相差这么多度以上，算错得开


@lru_cache(None)
def load(name, folder):
    return Frame.load(name, folder)


def known_pits(frame, name):
    return np.array([frame.to_cell(p) for p in FRAMES[name]["pits"] or LIKELY])


def light_and_noise(frame, name):
    """每种颜色的对数光照梯度（每格），和当地板面噪声方差的倒数。已知的坑附近不算进噪声。"""
    r, g = contrast_and_slope(frame, frame.light)
    away = np.min([np.hypot(frame.gx - x, frame.gy - y) for x, y in known_pits(frame, name)], 0) > GUARD
    ok = (frame.lit & away).astype(np.float32)
    noise2 = np.stack([blur((blur(a, SIZE) - blur(a, 2.5 * SIZE)) ** 2 * m, 12) / np.maximum(blur(m, 12), 0.05) for a, m in zip(r, ok)])
    return g, frame.lit / (noise2 + 1e-9)


def per_mrad(frame, name):
    """坑壁每倾斜 1 mrad 带来多少信噪比，每个位置一个值。"""
    g, weight = light_and_noise(frame, name)
    return EFFECTIVE_MM / 1000 / frame.cell_mm * np.sqrt((weight * (g ** 2).sum(1)).sum(0) / 2)


def per_mrad_strict(frame, name):
    """同上，但把反光变化也当成未知数，要求三种颜色逐点把它和坡度分开。"""
    g, weight = light_and_noise(frame, name)
    here = frame.lit.all(0)
    weak, strong = sensitivity(weight[:, here], np.moveaxis(g, 1, -1)[:, here])
    out = np.zeros(here.shape)
    out[here] = EFFECTIVE_MM / 1000 / frame.cell_mm * np.sqrt((weak ** 2 + strong ** 2) / 2)
    return out


def widest_angle(g):
    """三种颜色的光照方向，两两之间最多差多少度。"""
    way = np.degrees(np.arctan2(g[:, 1], g[:, 0]))
    return np.max([np.abs((way[a] - way[b] + 180) % 360 - 180) for a, b in ((0, 1), (0, 2), (1, 2))], 0)


def press(job):
    """返回每个仿真坑的 (宽度, 坡度, 两种信噪比, 当地最大的光照变化, 方向最多差多少度, AI 分数)。"""
    folder, name, chunk, models, split = job
    frame, rng, rows = load(name, folder), np.random.default_rng(700 + chunk), []
    pits, usable = known_pits(frame, name), frame.lit.any(0)
    clear = np.min([np.hypot(frame.gx - x, frame.gy - y) for x, y in pits], 0) > GUARD
    spots = np.argwhere(clear & frame.lit.all(0) & (frame.to_edge >= 6))
    easy, strict = per_mrad(frame, name), per_mrad_strict(frame, name)
    g, _ = light_and_noise(frame, name)
    change, angle = np.hypot(g[:, 0], g[:, 1]).max(0) / frame.cell_mm, widest_angle(g)
    for _ in range(MAPS):
        light, placed = place(frame, pits, spots, rng, EACH)
        heat = heat_map(frame, features(frame, light), usable, models, split)
        rows += [(w, s, s * easy[y, x], s * strict[y, x], change[y, x], angle[y, x], top_near(heat, x, y)) for x, y, w, s in placed]
    return rows


def twins(job):
    """在一个真坑周围 5 cm 内压上同样大小的仿真坑。返回真坑的 (宽度, 深度, 信噪比, 分数)，和每个仿真坑的 (信噪比, 分数)。"""
    folder, name, index, models, split = job
    frame, pit, rng = load(name, folder), FRAMES[name]["pits"][index], np.random.default_rng(3)
    planes, clipped = read_raw(find_file(folder, FRAMES[name]["file"]), FRAMES[name]["bits"])
    found = measure(planes, clipped, pit)
    size = found["width"] / 2.355 / frame.cell_mm
    slope = np.exp(-0.5) * found["depth"] / (found["width"] / 2.355)
    noise, usable, pits = per_mrad(frame, name), frame.lit.any(0), known_pits(frame, name)
    x0, y0 = pits[index]
    clear = np.min([np.hypot(frame.gx - x, frame.gy - y) for x, y in pits], 0) > GUARD + size
    spots = np.argwhere(clear & frame.lit.all(0) & (frame.to_edge >= 6) & (np.hypot(frame.gx - x0, frame.gy - y0) * frame.cell_mm < 50))

    def look(light, places):
        heat = heat_map(frame, features(frame, light), usable, models, split)
        return [(1000 * slope * noise[y, x], top_near(heat, x, y)) for x, y in places]

    real, rows = look(frame.light, [(int(round(x0)), int(round(y0)))])[0], []
    for _ in range(6):
        shift, placed = np.zeros((2, frame.h, frame.w), np.float32), []
        for _ in range(300):
            y, x = spots[rng.integers(len(spots))]
            if len(placed) < 5 and all(np.hypot(x - a, y - b) >= 7 * size + 2 for a, b in placed):
                shift += np.stack(dent_shift(frame, x, y, size, slope * EFFECTIVE_MM / frame.cell_mm))
                placed.append((int(x), int(y)))
        rows += look(np.where(frame.lit, relight(frame, frame.light, shift), 0), placed)
    return (found["width"], found["depth"], *real), rows


def solve(columns, hit):
    """逻辑回归，返回每一列的系数。"""
    def miss(p):
        return np.sum(np.logaddexp(0, -np.where(hit, 1, -1) * np.clip(columns @ p, -40, 40)))

    rest = [0.0] * (columns.shape[1] - 2)
    return min((minimize(miss, [*s, *rest], method="BFGS") for s in ([3.0, -5.0], [1.0, 0.0])), key=lambda r: r.fun).x


def curve(x, hit):
    """S 形曲线：检出率随 x 的对数变化。返回预测函数，以及查出一半、查出八成的位置。"""
    lx = np.log(np.maximum(x, 1e-3))
    k, c = solve(np.stack([lx, np.ones(len(lx))], 1), hit)
    return lambda v: 1 / (1 + np.exp(-np.clip(k * np.log(np.maximum(v, 1e-3)) + c, -40, 40))), np.exp(-c / k), np.exp((np.log(4) - c) / k)


def misfit(rate, hit):
    """预测和实际差多远，越小越好。"""
    rate = np.clip(rate, 1e-9, 1 - 1e-9)
    return -2 * np.sum(np.where(hit, np.log(rate), np.log(1 - rate)))


def spread_gain(pits, hits, rounds=300):
    """信噪比相同时，方向错得开的地方，查出一半需要的信噪比是别处的几倍。三张照片各自和合起来，附 90% 区间。"""
    def ratio(x, apart, photo, hit):
        flags = [photo == p for p in np.unique(photo)[1:]]  # 每张照片各有自己的一半位置
        k, _, b, *_ = solve(np.stack([np.log(np.maximum(x, 1e-3)), np.ones(len(x)), apart, *flags], 1).astype(float), hit)
        return np.exp(-b / k)

    rng, groups = np.random.default_rng(0), [[n] for n in PHOTOS] + [list(PHOTOS)]
    for group in groups:
        x = np.concatenate([pits[n][:, 2] for n in group])
        apart = np.concatenate([pits[n][:, 5] > APART for n in group])
        photo, hit = np.concatenate([np.full(len(pits[n]), k) for k, n in enumerate(group)]), np.concatenate([hits[n] for n in group])
        spread = []
        for _ in range(rounds):
            i = rng.integers(len(x), size=len(x))
            spread.append(ratio(x[i], apart[i], photo[i], hit[i]))
        label = PHOTOS[group[0]] if len(group) == 1 else "三张合起来"
        print(f"{label}：方向错开 {APART} 度以上的坑占 {apart.mean():.0%}，查出一半需要的信噪比是别处的 {ratio(x, apart, photo, hit):.2f} 倍"
              f"（90% 区间 {np.percentile(spread, 5):.2f}～{np.percentile(spread, 95):.2f}）")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data")
    parser.add_argument("--work", default="work")
    parser.add_argument("--results", default="results", help="evaluate.py 的结果，用来读报警线")
    parser.add_argument("--out", default="results/principle")
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    args = parser.parse_args()
    alarm = json.loads((Path(args.results) / "alarm.json").read_text(encoding="utf-8"))["alarm"]
    ready = [m for _, m in load_models(args.work, "rgb")]
    with ProcessPoolExecutor(args.jobs) as pool:
        crossed = list(pool.map(learn, [(args.data, (0, 1, 2), s, True, [""]) for s in range(SEEDS)]))
        jobs = [(args.data, n, k, crossed if n == "steel_a" else ready, n == "steel_a") for n in PHOTOS for k in range(CHUNKS)]
        found = list(pool.map(press, jobs))
        pairs = [(n, k) for n in ("steel_a", "steel_b") for k in range(len(FRAMES[n]["pits"]))]
        copies = list(pool.map(twins, [(args.data, n, k, crossed if n == "steel_a" else ready, n == "steel_a") for n, k in pairs]))
    pits = {n: np.array([r for job, rows in zip(jobs, found) if job[1] == n for r in rows]) for n in PHOTOS}
    hits = {n: p[:, 6] >= alarm for n, p in pits.items()}
    print(f"报警线 {alarm}。每行的曲线都只用旧照片拟合，再预测另外两张照片：")
    for label, column in (("只看坡度", 1), ("信噪比", 2), ("信噪比，反光也当未知数", 3)):
        rate, half, most = curve(pits["steel_a"][:, column], hits["steel_a"])
        print(f"  {label}：旧照片查出一半 {half:.2f}，查出八成 {most:.2f}")
        for n in ("steel_b", "aluminium"):
            p = rate(pits[n][:, column])
            print(f"    {PHOTOS[n]}：预测 {p.mean():.0%}，实际 {hits[n].mean():.0%}，偏差 {misfit(p, hits[n]):.0f}；它自己的一半在 {curve(pits[n][:, column], hits[n])[1]:.2f}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rate = curve(pits["steel_a"][:, 2], hits["steel_a"])[0]
    with open(out / "signal_noise.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["照片", "信噪比从", "信噪比到", "中位信噪比", "查出", "总数", "旧照片曲线的预测"])
        for n in PHOTOS:
            for low, high in zip(BINS[:-1], BINS[1:]):
                m = (pits[n][:, 2] >= low) & (pits[n][:, 2] < high)
                writer.writerow([PHOTOS[n], low, high, round(float(np.median(pits[n][m, 2])), 2), int(hits[n][m].sum()), int(m.sum()), round(float(rate(pits[n][m, 2]).mean()), 3)])
    with open(out / "signal_noise_pits.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["照片", "宽度_mm", "坡度_mrad", "信噪比", "信噪比_反光未知", "光照变化_每毫米", "光照方向最多差_度", "AI分数", "查出"])
        for n in PHOTOS:
            writer.writerows([PHOTOS[n], *(round(float(v), 3) for v in p), int(h)] for p, h in zip(pits[n], hits[n]))
    spread_gain(pits, hits)
    table = []
    for (n, k), (real, rows) in zip(pairs, copies):
        score = np.array([v for _, v in rows])
        table.append([PHOTOS[n], k + 1, round(real[0], 1), round(real[1], 3), round(real[2], 1), round(float(rate(np.array([real[2]]))[0]), 2), round(real[3], 2),
                      int((score >= alarm).sum()), len(score), round(float(np.median(score)), 2)])
        print(f"{PHOTOS[n]} {k + 1} 号真坑：信噪比 {real[2]:.1f}，按曲线查出的机会 {table[-1][5]:.0%}，AI 给 {real[3]:.2f} 分；"
              f"旁边同样大小的仿真坑查出 {table[-1][7]}/{len(score)}，中位 {np.median(score):.2f} 分")
    with open(out / "twins.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["照片", "真坑", "宽度_mm", "深度_mm", "真坑信噪比", "按曲线查出的机会", "真坑分数", "仿真坑查出", "仿真坑总数", "仿真坑分数中位"])
        writer.writerows(table)
    places(args.data)


def places(folder):
    """不放坑，只从照片算：平缓的地方占多少；挪一次位置能补上多少。"""
    maps = {}
    for n in PHOTOS:
        frame = load(n, folder)
        good, s = frame.lit.all(0) & (frame.to_edge >= 6), per_mrad(frame, n)
        g, _ = light_and_noise(frame, n)
        change = (np.hypot(g[:, 0], g[:, 1]).max(0) / frame.cell_mm)[good]
        maps[n] = frame, good, s
        print(f"{PHOTOS[n]}：每 1 mrad 的信噪比，中位 {np.median(s[good]):.2f}，最差的一成低于 {np.percentile(s[good], 10):.2f}；"
              f"光照变化不到每毫米 1.5% 的地方占 {np.mean(change < 0.015):.0%}")
    (one, ok_a, a), (two, ok_b, b) = maps["steel_a"], maps["steel_b"]
    (wy, wx), _, _ = carry("steel_b", "steel_a", two, one)
    y, x = np.where(ok_a & (wy > 0) & (wx > 0) & (wy < two.h - 1) & (wx < two.w - 1))
    v, u = np.round(wy[y, x]).astype(int), np.round(wx[y, x]).astype(int)
    both = ok_b[v, u]
    p, q = a[y, x][both], b[v, u][both]
    area = both.sum() * one.cell_mm ** 2 / 100
    print(f"两张钢板照片都看得清的 {area:.0f} 平方厘米里，每 1 mrad 信噪比不到 0.6 的地方：只看旧照片 {np.mean(p < 0.6):.0%}，"
          f"只看没见过的照片 {np.mean(q < 0.6):.0%}，两张合起来 {np.mean(np.hypot(p, q) < 0.6):.0%}")


if __name__ == "__main__":
    main()
