"""用公开的真实零件检验：规律对不对，只用仿真坑训练的 AI 能不能找到真缺陷，灯该怎么摆。

数据是 CSEM-MISD 里的垫圈（https://zenodo.org/records/7410513 ，下载 washer.tar.gz 并解压）：50 个金属垫圈，每个用 108 盏灯
从不同方向各拍一张，缺陷由人工标注。许可是 CC BY-NC-ND 4.0，只能自己下载，图片和加工后的图片都不能再分发，所以仓库里只有数字。

和灯框的区别：这里灯的方向是已知的，相机不动、逐盏换灯。坑壁倾斜，等于把灯的方向错开，是同一条规律的另一种写法。
光可以叠加，把几盏灯的照片相加，就是它们同时亮的照片，所以能拼出任意排布的三色光。

  python src/washers.py law       一半的灯解出坡度，预测另一半
  python src/washers.py exam      只用仿真坑训练，考真缺陷；对照是方向打乱、用真标注训练、不训练
  python src/washers.py lights    换不同的灯光排布，各自重新训练和考试
"""
import argparse
import csv
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingClassifier

from frames import blur, masked_blur
from physics import SCALES, features

SIZE = 512
RINGS, AROUND = 9, 12              # 9 圈灯，每圈 12 盏；编号小的圈离相机近
UNIT = 0.01                        # 错位场的单位：1 份 = 坡度 10 mrad
STEEP = 2.2                        # 缺陷处的坡度起伏至少是干净处的几倍，才算“有坡度的缺陷”
ROUND = 2.5                        # 长宽比不到它的，算“坑状缺陷”；更细长的是刮槽
KINDS = ("仿真坑", "仿真坑，方向打乱", "真实标注", "只看规律，不训练", "只看明暗反差")
FALSE = (1, 3)                     # 每件允许几处误报


# ---- 数据 ----
class Lamps:
    """108 盏灯的方向。facet 是平面要倾斜多少，才能把这盏灯反射进相机。"""

    def __init__(self, root):
        v = np.genfromtxt(Path(root) / "light_vectors.csv", delimiter=",", skip_header=1)
        v /= np.linalg.norm(v, axis=1)[:, None]
        self.azimuth = np.degrees(np.arctan2(v[:, 1], v[:, 0])) % 360
        self.ring = np.repeat(np.arange(RINGS), AROUND)
        self.facet = (v[:, :2] / (1 + v[:, 2:3])).astype(np.float32)
        self.size = np.hypot(*self.facet.T)

    def near(self, centre, half, rings):
        """方位在 centre 左右 half 度以内、属于 rings 的灯。"""
        away = np.abs((self.azimuth - centre + 180) % 360 - 180)
        return np.where((away <= half) & np.isin(self.ring, rings))[0]


def parts(root, group):
    return [f"{group}/{p.name}" for p in sorted((Path(root) / group).iterdir()) if p.is_dir()]


def read(root, name, cache):
    """返回 (108, 512, 512) 的亮度、零件范围、标注的缺陷。"""
    store = Path(cache) / f"{name.replace('/', '_')}.npz"
    if not store.exists():
        folder = Path(root) / name
        stem = next(folder.glob("*_mask.png")).name[:-len("_mask.png")]

        def one(tail):
            a = np.asarray(Image.open(folder / f"{stem}_{tail}.png"))
            return a if a.ndim == 2 else a[..., 0]

        stack = np.stack([one(f"{r}{a:02d}") for r in range(1, RINGS + 1) for a in range(1, AROUND + 1)])
        store.parent.mkdir(parents=True, exist_ok=True)
        np.savez(store, stack=stack.astype(np.uint8), part=one("segmentation") > 127, bad=one("mask") > 127)
    z = np.load(store)
    return z["stack"].astype(np.float32), z["part"], z["bad"]


# ---- 零件自己的形状 ----
def own_shape(stack, part, bad, lamps):
    """垫圈中间平、边缘圆。用平的那一圈量出“亮度随灯的方向怎样变”，再求每个半径处的坡度。

    返回：亮度曲线（对数）、每个像素自己的坡度、归一化半径，以及每个半径处一个坡度能解释多少亮度变化。
    """
    y, x = np.where(ndi.binary_fill_holes(part))
    gy, gx = np.mgrid[:SIZE, :SIZE]
    radius, angle = np.hypot(gx - x.mean(), gy - y.mean()), np.arctan2(gy - y.mean(), gx - x.mean())
    clean = part & ~ndi.binary_dilation(bad, iterations=3)
    inner, outer = radius[part].min(), np.percentile(radius[part], 99.7)
    place, steps, around = (radius - inner) / (outer - inner), 32, np.degrees(angle) % 360
    seen = np.full((steps, len(lamps.ring), AROUND), np.nan)
    for k in range(steps):
        for a in range(AROUND):
            here = clean & (place >= k / steps) & (place < (k + 1) / steps) & (around >= 30 * a) & (around < 30 * a + 30)
            if here.sum() > 20:
                seen[k, :, a] = np.median(stack[:, here], 1)
    middle = np.radians(np.arange(AROUND) * 30 + 15)
    facing = np.cos(middle[None] - np.radians(lamps.azimuth)[:, None])
    tilted = [np.nanmean([np.nansum(seen[k, i] * facing[i]) / max(np.nansum(seen[k, i]), 1e-3) for i in np.where(lamps.ring < 4)[0]])
              for k in range(6, 26)]
    flat = int(np.argmin(np.abs(tilted))) + 6
    level = [np.nanmean(seen[flat - 1:flat + 2][:, lamps.ring == r]) for r in range(RINGS)]
    curve = PchipInterpolator(lamps.size[::AROUND] ** 2, np.log(np.maximum(level, 0.3)), extrapolate=True)
    slope, told = np.full(steps, np.nan), np.full(steps, np.nan)
    for k in range(steps):
        use = np.isfinite(seen[k]) & (seen[k] < 235) & (seen[k] > 2) & (lamps.ring[:, None] < 7)
        if use.sum() < 300:
            continue
        log, weight = np.log(seen[k][use]), np.sqrt(seen[k][use])

        def miss(s):
            away = (lamps.facet[:, None, 0] + s * np.cos(middle)) ** 2 + (lamps.facet[:, None, 1] + s * np.sin(middle)) ** 2
            gap = log - curve(np.minimum(away, 0.9))[use]
            return np.average((gap - np.average(gap, weights=weight)) ** 2, weights=weight)

        best = min((minimize_scalar(miss, bounds=b, method="bounded") for b in ((-1, 0), (0, 1))), key=lambda r: r.fun)
        slope[k], told[k] = best.x, 1 - best.fun / np.average((log - np.average(log, weights=weight)) ** 2, weights=weight)
    known = np.isfinite(slope)
    slope = ndi.gaussian_filter1d(np.interp(np.arange(steps), np.where(known)[0], slope[known]), 0.7)
    own = np.interp(place, (np.arange(steps) + 0.5) / steps, slope)
    return curve, own * np.cos(angle), own * np.sin(angle), place, told


def stretch_of(mask):
    """标注区域的长宽比。"""
    y, x = np.where(mask)
    jitter = np.random.default_rng(0).uniform(-0.3, 0.3, (2, len(x)))
    size = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(np.stack([x, y]) + jitter)), 0.08))
    return float(size[1] / size[0])


def solve_tilt(stack, part, curve, sx, sy, lamps, chosen):
    """逐像素解出坡度变化（两个方向）和反光变化。chosen 是用哪些灯。"""
    smooth = np.stack([masked_blur(stack[i], part, 1.0) for i in chosen])
    log, weight = np.log(smooth + 0.5), np.where((smooth > 3) & (smooth < 235), smooth / (smooth + 15), 0)
    steeper, tx, ty, stain = curve.derivative(), sx.copy(), sy.copy(), np.zeros_like(sx)
    for _ in range(3):
        left, right = np.zeros((SIZE, SIZE, 3, 3), np.float32), np.zeros((SIZE, SIZE, 3), np.float32)
        for j, i in enumerate(chosen):
            mx, my = lamps.facet[i, 0] + tx, lamps.facet[i, 1] + ty
            q = np.minimum(mx * mx + my * my, 0.9)
            d = 2 * steeper(q)
            row = np.stack([d * mx, d * my, np.ones_like(d)], -1).astype(np.float32)
            gap = (log[j] - curve(q) - stain).astype(np.float32)
            w = (weight[j] / (1 + (gap / 0.5) ** 2)).astype(np.float32)
            left += w[..., None, None] * row[..., :, None] * row[..., None, :]
            right += (w * gap)[..., None] * row
        left += np.diag([0.3, 0.3, 1e-3]).astype(np.float32)
        step = np.linalg.solve(left, right[..., None])[..., 0]
        tx, ty = tx + np.clip(step[..., 0], -0.25, 0.25), ty + np.clip(step[..., 1], -0.25, 0.25)
        stain = stain + np.clip(step[..., 2], -1, 1)
    return tx - sx, ty - sy, stain


def study(job):
    """每个零件只算一次：形状、标注的缺陷各有多陡。结果存进缓存。"""
    root, name, cache = job
    store = Path(cache) / f"{name.replace('/', '_')}.pkl"
    if not store.exists():
        lamps, (stack, part, bad) = Lamps(root), read(root, name, cache)
        curve, sx, sy, place, told = own_shape(stack, part, bad, lamps)
        dx, dy, _ = solve_tilt(stack, part, curve, sx, sy, lamps, np.where(lamps.ring < 6)[0])
        inside = (place > 0.08) & (place < 0.93)  # 最外和最里的圆角太陡，不参与
        clean = part & ~ndi.binary_dilation(bad, iterations=4) & inside
        rough = np.hypot(dx - masked_blur(dx, clean, 9), dy - masked_blur(dy, clean, 9))
        usual, (label, count), found = np.sqrt(np.mean(rough[clean] ** 2)), ndi.label(ndi.binary_dilation(bad)), []
        for i in range(1, count + 1):
            here = (label == i) & bad & part
            if here.sum() >= 12 and 0.08 < place[here].mean() < 0.93:
                found.append((i, int(here.sum()), float(np.sqrt(np.mean(rough[here] ** 2))), stretch_of(here)))
        r = np.linspace(0, 0.9, 8193)
        store.write_bytes(pickle.dumps(dict(curve=(curve.x, curve(curve.x)), sx=sx.astype(np.float32), sy=sy.astype(np.float32), place=place.astype(np.float32),
                                            bright=np.exp(curve(r)).astype(np.float32), change=(2 * curve.derivative()(r) * np.exp(curve(r))).astype(np.float32),
                                            label=label.astype(np.int32), defects=[(i, n, s / usual, s, long) for i, n, s, long in found], told=told)))
    return pickle.loads(store.read_bytes())


# ---- 检验一：一半的灯预测另一半 ----
def half_and_half(job):
    """每处缺陷：另一半灯下的亮暗变化，有多少能用“坡度加反光”解释，有多少能只用反光解释。"""
    root, name, cache = job
    lamps, (stack, part, bad), known = Lamps(root), read(root, name, cache), study(job)
    curve = PchipInterpolator(*known["curve"], extrapolate=True)
    sx, sy, odd = known["sx"].astype(float), known["sy"].astype(float), np.arange(len(lamps.ring)) % AROUND % 2 == 1
    dx, dy, stain = solve_tilt(stack, part, curve, sx, sy, lamps, np.where((lamps.ring < 6) & ~odd)[0])
    clean = part & ~ndi.binary_dilation(bad, iterations=4) & (known["place"] > 0.08) & (known["place"] < 0.93)

    def over(a):
        return a - masked_blur(a, clean, 9)

    seen, tilt = [], []
    for i in np.where((lamps.ring < 6) & odd)[0]:
        smooth = masked_blur(stack[i], part, 1.0)
        seen.append(np.where((smooth > 3) & (smooth < 235), over(np.log(smooth + 0.5)), np.nan))
        away = (lamps.facet[i, 0] + sx + dx) ** 2 + (lamps.facet[i, 1] + sy + dy) ** 2
        tilt.append(over(curve(np.minimum(away, 0.9)) + stain))
    seen, tilt, stain, rows = np.array(seen, np.float32), np.array(tilt, np.float32), over(stain), []
    for i, area, ratio, slope, long in known["defects"]:
        here = (known["label"] == i) & bad & part
        o, t = seen[:, here], tilt[:, here]
        ok, s = np.isfinite(o), np.broadcast_to(stain[here], o.shape)
        total = np.sum(o[ok] ** 2)
        rows.append([name, i, area, round(long, 3), round(ratio, 3), round(1000 * slope, 1), round(float(1 - np.sum((o - t)[ok] ** 2) / total), 3),
                     round(float(1 - np.sum((o - s)[ok] ** 2) / total), 3), round(float(np.corrcoef(o[ok], t[ok])[0, 1]), 3)])
    return rows


# ---- 三色光和仿真坑 ----
class Part:
    """拼好三色光的零件。接口和 Frame 一样，所以能直接用 physics.features。"""

    def __init__(self, root, name, cache, groups):
        lamps, (stack, part, bad), known = Lamps(root), read(root, name, cache), study((root, name, cache))
        self.h = self.w = SIZE
        self.name, self.groups, self.facet = name, groups, lamps.facet
        self.bright, self.change, self.sx, self.sy = known["bright"], known["change"], known["sx"], known["sy"]
        self.label, self.defects, self.bad, self.back = known["label"], known["defects"], bad, 8.0
        light = np.stack([stack[g].mean(0) for g in groups])
        area = part & (known["place"] > 0.08) & (known["place"] < 0.93)
        self.lit = np.stack([area & (a > 3) & (a < 235) for a in light])
        self.light = np.where(self.lit, light, 0).astype(np.float32)
        self.usable = self.lit.any(0)
        self.to_edge = ndi.distance_transform_edt(self.usable)
        self.gy, self.gx = np.mgrid[:SIZE, :SIZE].astype(np.float32)
        self.clean = self.usable & ~ndi.binary_dilation(bad, iterations=8)
        self.base, self.known_slope = self.look(0, 0, True)

    def look(self, ux, uy, slope=False):
        """表面再错开 (ux, uy) 份以后，三种颜色各有多亮。约定和 dent_shift 相同：坑的错位指向坑中心。"""
        tx, ty = (self.sx - UNIT * ux).astype(np.float32), (self.sy - UNIT * uy).astype(np.float32)
        level, steep = [], []
        for group in self.groups:
            total = gx = gy = 0
            for i in group:
                mx, my = self.facet[i, 0] + tx, self.facet[i, 1] + ty
                k = (np.minimum(mx * mx + my * my, 0.8999) * (8192 / 0.9)).astype(np.int32)
                total = total + self.bright[k]
                if slope:
                    gx, gy = gx - self.change[k] * mx, gy - self.change[k] * my
            level.append(total)
            if slope:
                steep.append([UNIT * gx / total, UNIT * gy / total])
        return (np.stack(level), np.array(steep, np.float32)) if slope else np.stack(level)


def between(rng, low, high):
    return np.exp(rng.uniform(np.log(low), np.log(high)))


def press(part, rng, scramble=False, count=26):
    """在干净的地方压仿真坑（标签 1），再加上长波浪、划痕、污迹和凸包当反例（标签 0），-1 不参与训练。"""
    spots = np.argwhere(part.clean & (part.to_edge > 5))
    label, paint = np.zeros((SIZE, SIZE), np.int8), np.zeros((SIZE, SIZE), np.float32)
    paint = np.stack([paint] * 3)
    shift = np.zeros((3, 2, SIZE, SIZE), np.float32)

    def axes(cx, cy, angle):
        dx, dy, c, s = part.gx - cx, part.gy - cy, np.cos(angle), np.sin(angle)
        return dx * c + dy * s, -dx * s + dy * c

    for _ in range(rng.integers(3, 8)):
        (cy, cx), angle, width = spots[rng.integers(len(spots))], rng.uniform(0, np.pi), between(rng, 1.2, 6)
        a, b = axes(cx, cy, angle)
        wave = np.exp(-0.5 * (b / width) ** 2 - 0.5 * (a / (rng.uniform(5, 14) * width)) ** 2) * b / width * rng.choice([-1, 1]) * between(rng, 1, 8) * 1.65
        shift[:, 0] -= wave * np.sin(angle)
        shift[:, 1] += wave * np.cos(angle)
    for _ in range(rng.integers(8, 14)):
        (cy, cx), width, length = spots[rng.integers(len(spots))], rng.uniform(0.5, 1.2), rng.uniform(4, 30)
        a, b = axes(cx, cy, rng.uniform(0, np.pi))
        line = np.exp(-0.5 * ((b - rng.normal(0, 0.01) * a * a) / width) ** 2) / (1 + np.exp(np.clip((np.abs(a) - length) * 2, -50, 50)))
        level = rng.choice([-1, 1], p=[0.75, 0.25]) * between(rng, 0.05, 0.6)
        paint += (line[None] * (level * (1 + rng.normal(0, 0.15, 3)))[:, None, None]).astype(np.float32)
    for _ in range(rng.integers(6, 11)):
        (cy, cx), size = spots[rng.integers(len(spots))], between(rng, 1.25, 5)
        level = rng.choice([-1, 1], p=[0.8, 0.2]) * between(rng, 0.04, 0.4)
        blot = np.exp(-((part.gx - cx) ** 2 + (part.gy - cy) ** 2) / 2 / size ** 2)
        paint += (blot[None] * (level * (1 + rng.normal(0, 0.1, 3)))[:, None, None]).astype(np.float32)
    placed = []
    for _ in range(400):
        if len(placed) >= count:
            break
        cy, cx = spots[rng.integers(len(spots))] + rng.uniform(-0.5, 0.5, 2)
        size, stretch, angle = between(rng, 1.0, 5), np.exp(rng.uniform(0, 0.8)), rng.uniform(0, np.pi)
        if any(np.hypot(cx - x, cy - y) < 3 * (size * stretch + s) for x, y, s in placed):
            continue
        reach = between(rng, 2, 25) * (1 if rng.random() < 0.75 else -1)  # 坑壁最陡 20～250 mrad，负的是凸包
        a, b = axes(cx, cy, angle)
        a, b = a / stretch, b * stretch
        far = np.sqrt(a * a + b * b)
        push = reach / size * np.exp(0.5 - far ** 2 / 2 / size ** 2)
        ga, gb, c, s = a / stretch * push, b * stretch * push, np.cos(angle), np.sin(angle)
        one = -np.stack([ga * c - gb * s, ga * s + gb * c]).astype(np.float32)
        for k in range(3):
            turn = rng.uniform(0, 2 * np.pi) if scramble else 0.0
            shift[k, 0] += np.cos(turn) * one[0] - np.sin(turn) * one[1]
            shift[k, 1] += np.sin(turn) * one[0] + np.cos(turn) * one[1]
        label[(far <= 2 * size) & (label == 0)] = -1
        if reach > 0:
            label[far <= max(1.0, 0.45 * size)] = 1
        placed.append((cx, cy, size * stretch))
    level = np.stack([part.look(*shift[k])[k] for k in range(3)]) if scramble else part.look(*shift[0])
    return np.where(part.lit, part.light * np.clip(level / part.base, 0.1, 8) * np.exp(paint), 0), label


# ---- 训练和考试 ----
def sample(job):
    root, name, cache, groups, kind, seed = job
    part, rng = Part(root, name, cache, groups), np.random.default_rng(seed)
    if kind == "真实标注":
        x = features(part, part.light)
        steep = [i for i, _, ratio, *_ in part.defects if ratio >= STEEP]
        yes, no = np.isin(part.label, steep) & part.bad & part.usable, part.usable & ~ndi.binary_dilation(part.bad, iterations=6)
    else:
        light, label = press(part, rng, kind == "仿真坑，方向打乱")
        x = features(part, light)
        yes, no = part.clean & (label == 1), part.clean & (label == 0)
    yes, no = (np.argwhere(m) for m in (yes, no))
    yes, no = yes[rng.permutation(len(yes))[:1500]], no[rng.permutation(len(no))[:3000]]
    spots = np.concatenate([yes, no])
    return x[spots[:, 0], spots[:, 1]], np.r_[np.ones(len(yes)), np.zeros(len(no))]


def learn(pool, root, names, cache, groups, kind, seeds):
    """安排训练，返回一个函数，调用它得到几个种子各自的模型。"""
    if kind in KINDS[3:]:
        return lambda: None
    made = [[pool.submit(sample, (root, n, cache, groups, kind, 10000 * seed + i)) for i, n in enumerate(names)] for seed in range(seeds)]

    def finish():
        waiting = [pool.submit(fit, [m.result() for m in part], seed) for seed, part in enumerate(made)]
        return [w.result() for w in waiting]

    return finish


def fit(made, seed):
    model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=15, min_samples_leaf=40,
                                           l2_regularization=1.0, random_state=seed)
    return model.fit(np.concatenate([a for a, _ in made]), np.concatenate([b for _, b in made]))


def examine(job):
    """每组返回两样：每处缺陷的 (坡度是干净处的几倍, 长宽比, 最高分)，和干净处的局部最高分，从高到低。"""
    root, name, cache, groups, exam = job
    part = Part(root, name, cache, groups)
    x, result = features(part, part.light), {}
    for kind, models in exam.items():
        if kind == "只看规律，不训练":
            heat = np.max(x[..., [21 * i for i in range(len(SCALES))]], -1)
        elif kind == "只看明暗反差":
            heat = np.max(np.abs(x[..., [21 * i + 9 + c for i in range(len(SCALES)) for c in range(3)]]), -1)
        else:
            heat = np.zeros((SIZE, SIZE))
            heat[part.usable] = np.mean([m.predict_proba(x[part.usable])[:, 1] for m in models], 0)
        heat = np.where(part.usable, blur(heat.astype(np.float32), 0.8), 0)
        hits = [(ratio, long, float(heat[ndi.binary_dilation(part.label == i)].max())) for i, _, ratio, _, long in part.defects]
        far = part.clean & (part.to_edge > 3) & (heat == ndi.maximum_filter(heat, 9))
        result[kind] = hits, sorted(heat[far].tolist(), reverse=True)[:80]
    return name, result


def grade(found, kind, longest=ROUND, together=False, rounds=1000):
    """每件最多误报 1 处、3 处时，有坡度的缺陷查出多少，附按零件重抽样的 90% 区间，最后是缺陷数。

    报警线按每件各自定；together 为真时所有零件共用一条线，平均每件误报 1 处、3 处。longest 是只算长宽比多大以内的。
    """
    hits = [np.array([h[2] for h in r[kind][0] if h[0] >= STEEP and h[1] < longest]) for _, r in found]
    false = [np.array(r[kind][1]) for _, r in found]
    own = {q: [hits[i] > false[i][min(q, len(false[i]) - 1)] for i in range(len(found))] for q in FALSE}

    def rate(pick, q):
        if together:
            line = np.sort(np.concatenate([false[i] for i in pick]))[::-1][q * len(pick)]
            return np.mean(np.concatenate([hits[i] for i in pick]) > line)
        return np.mean(np.concatenate([own[q][i] for i in pick]))

    rng, out = np.random.default_rng(0), []
    draws = [rng.integers(len(found), size=len(found)) for _ in range(rounds)]
    for q in FALSE:
        out += [rate(range(len(found)), q), *np.percentile([rate(d, q) for d in draws], [5, 95])]
    return [round(float(v), 3) for v in out] + [sum(map(len, hits))]


def cross(pool, root, cache, groups, kinds, seeds):
    """两折：用一半零件的干净处训练，考另一半。"""
    halves = [parts(root, "Train"), parts(root, "Test")]
    plans = [(test, {k: learn(pool, root, train, cache, groups, k, seeds) for k in kinds}) for train, test in (halves, halves[::-1])]
    waiting = []
    for test, exam in plans:
        exam = {k: finish() for k, finish in exam.items()}
        waiting += [pool.submit(examine, (root, n, cache, groups, exam)) for n in test]
    return [w.result() for w in waiting]


def layouts(lamps):
    """要比较的灯光排布：名字 -> 三种颜色各用哪些灯。"""
    low, every = [0, 1, 2, 3], {}
    for gap in (120, 90, 60, 30, 0):
        every[f"三色各在一侧，相隔 {gap} 度"] = [lamps.near(k * gap, 30, low) for k in range(3)]
    for rings, angle in (([0], 80), ([1], 75), ([2], 70), ([3], 60), ([4], 45), ([5], 30)):
        every[f"相隔 120 度，灯在仰角 {angle} 度"] = [lamps.near(k * 120, 30, rings) for k in range(3)]
    every["每色两侧对着照"] = [np.r_[lamps.near(k * 60, 16, low), lamps.near(k * 60 + 180, 16, low)] for k in range(3)]
    every["单色一整圈"] = [np.where(np.isin(lamps.ring, low))[0]] * 3
    return every


def visible(job):
    """按报告里的公式，每倾斜 1 mrad 有多少信噪比：只看照片和灯的方向，不看 AI。"""
    root, name, cache, groups = job
    part, total = Part(root, name, cache, groups), 0
    same = all(np.array_equal(groups[0], g) for g in groups)
    for k in range(1 if same else 3):
        back = masked_blur(part.light[k], part.lit[k], part.back)
        r = np.where(part.lit[k], part.light[k] / np.maximum(back, 1e-3) - 1, 0)
        band = blur(r, 1.25) - blur(r, 3.1)
        noise2 = masked_blur(band ** 2, part.clean, 12) + 1e-9
        total = total + (part.known_slope[k] ** 2).sum(0) / noise2
    return float(np.median(np.sqrt(total / 2)[part.clean & part.lit.all(0)]) * 0.001 / UNIT)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["law", "exam", "lights"])
    parser.add_argument("--washers", default="data/Washer", help="解压后的 Washer 文件夹")
    parser.add_argument("--cache", default="work/washers")
    parser.add_argument("--out", default="results/washers")
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--only", nargs="+", help="lights：只跑名字里带这些字的排布")
    args = parser.parse_args()
    root, out, rows = args.washers, Path(args.out), []
    out.mkdir(parents=True, exist_ok=True)
    everyone = parts(root, "Train") + parts(root, "Test")
    with ProcessPoolExecutor(args.jobs) as pool:
        shapes = list(pool.map(study, [(root, n, args.cache) for n in everyone]))
        if args.what == "law":
            told = np.array([np.nanmedian(s["told"]) for s in shapes])
            print(f"{len(everyone)} 个垫圈：每个半径只用一个坡度，解释 108 盏灯下亮度变化的 {np.median(told):.1%}（中位数，最低 {told.min():.1%}）")
            rows = [r for part in pool.map(half_and_half, [(root, n, args.cache) for n in everyone]) for r in part]
            table = np.array([r[3:] for r in rows], float)
            steep = table[:, 1] >= STEEP
            for label, pick in (("全部缺陷", steep | True), ("有坡度的缺陷", steep), ("其中坑状的", steep & (table[:, 0] < ROUND))):
                a = np.median(table[pick], 0)
                print(f"{label} {pick.sum()} 处：另一半灯下的变化，坡度加反光解释 {a[3]:.0%}，只用反光解释 {a[4]:.0%}；"
                      f"{np.mean(table[pick, 3] > table[pick, 4]):.0%} 的缺陷是前者更准；坡度起伏 {a[2]:.0f} mrad")
            head = ["零件", "缺陷", "面积_像素", "长宽比", "坡度是干净处的几倍", "坡度起伏_mrad", "坡度加反光解释", "只用反光解释", "相关系数"]
        else:
            lamps = Lamps(root)
            plans = layouts(lamps)
            if args.what == "exam":
                groups = plans["三色各在一侧，相隔 120 度"]
                found = cross(pool, root, args.cache, groups, KINDS, args.seeds)
                results, plans = {k: (found, k) for k in KINDS}, {k: groups for k in KINDS}
            else:
                plans, results = {k: g for k, g in plans.items() if not args.only or any(w in k for w in args.only)}, {}
            for name, groups in plans.items():
                found, kind = results[name] if args.what == "exam" else (cross(pool, root, args.cache, groups, KINDS[:1], args.seeds), KINDS[0])
                snr = float(np.median(list(pool.map(visible, [(root, n, args.cache, groups) for n in everyone]))))
                rows.append([name, *grade(found, kind), *grade(found, kind, np.inf), *grade(found, kind, together=True)[::3], round(snr, 4)])
                print(f"{name}：坑状缺陷，每件最多误报 1 处时查出 {rows[-1][1]:.0%}（{rows[-1][2]:.0%}～{rows[-1][3]:.0%}），3 处时 {rows[-1][4]:.0%}；"
                      f"连刮槽一起 {rows[-1][8]:.0%}、{rows[-1][11]:.0%}；共用报警线 {rows[-1][15]:.0%}、{rows[-1][16]:.0%}；每 1 mrad 的信噪比 {snr:.3f}", flush=True)
                (Path(args.cache) / f"found_{args.what}_{name.replace(' ', '')}.pkl").write_bytes(pickle.dumps(found))
            six = [f"误报{q}处_{w}" for q in FALSE for w in ("查出", "下限", "上限")]
            head = ["组别", *(f"坑状_{w}" for w in six), "坑状缺陷数", *(f"连刮槽_{w}" for w in six), "有坡度的缺陷数", "共用报警线_误报1处_查出", "共用报警线_误报3处_查出", "缺陷数", "每1mrad的信噪比"]
    path = out / f"{args.what}{'_' + '_'.join(args.only) if args.only else ''}.csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(head)
        writer.writerows(rows)


if __name__ == "__main__":
    main()
