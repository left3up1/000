"""用公开的真铝板照片检验：只看照片自己的光照背景，能不能算出真坑朝哪边变亮；只用仿真坑训练的 AI 能不能找到真坑。

数据是德国宇航中心（DLR）的飞机凹坑数据集（https://zenodo.org/records/17900121 ，MIT 许可），下载并解压
plates-11.08-fulldata-split.zip。这里只用没喷漆的那块铝板 plate0a：2 mm 厚，7 个真坑，用一条白光灯从不同位置拍了近九百张，
坑的范围由跟踪系统标出。灯是白光，相当于只有一种颜色；光照方向全部从照片自己的光照背景来，和我们自己的做法一样。

  python src/plates.py direction    变亮方向：理论和实测，对照是把同样的范围挪到没有坑的地方；--plate 可以换成喷漆的板
  python src/plates.py exam         特征、仿真和训练直接用 physics.py、train.py，一个参数都没改，只用绿色那种单通道模式；
                                    先考单张，再把灯位不同的两张换算到同一块板面上，分数取平均，考两张合判
  python src/plates.py repeats      先跑完上面两项。看 AI 的误报是不是反复落在同一处，那里服不服从规律；两次拍摄的光照方向差多少才有用
"""
import argparse
import csv
import os
import pickle
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from sklearn.ensemble import HistGradientBoostingClassifier

from frames import blur, masked_blur
from physics import features
from slope_exam import RandomLight
from train import GUARD, Simulator

BARE, ACROSS = "plate0a", 213    # 没喷漆的那块板；每张照片缩成横向多少格
# 参照图里 7 个坑的中心和裸铝板的四角，用来在别的照片里找出板的范围
DENTS = {0: (992, 166), 1: (554, 422), 2: (636, 200), 3: (733, 360), 4: (857, 475), 5: (868, 672), 6: (1150, 429)}
METAL = [(500, 85), (1232, 96), (1203, 918), (472, 905)]
GRID = np.mgrid[90:915:6, 475:1235:6]  # 板面坐标的格点，单位是参照图的像素；不同照片换算到这里才能对齐
APART = 20                        # 合判的两张至少隔多少张。照片是连续拍的，挨着的几乎一样
KINDS = ("仿真坑", "仿真坑，方向打乱", "只看规律，不训练", "只看明暗反差")
ALLOWED = (0.2, 1)                # 平均每次判断误报几处
SPOT = 20                         # 检查反复误报的位置时取多大半径，单位是参照图的像素
SMOOTH = 0.95                     # 坑外的亮度变化，平滑曲面至少解释这么多，才算光照平滑


def photos(root, plate=BARE):
    """照片编号 -> (照片, {坑号: 标注范围的文件})。"""
    found = {}
    for path in Path(root).rglob(f"*-mask-{plate}_*.png"):
        number, dent = re.match(rf"(\d+)-mask-{plate}_(\d+)", path.stem).groups()
        found.setdefault(number, {})[int(dent)] = path
    pictures = {p.name.split("-")[0]: p for p in Path(root).rglob("*-image.png")}
    return {n: (pictures[n], found[n]) for n in sorted(found) if n in pictures}


def shrink(path, size, nearest=False):
    how = Image.Resampling.NEAREST if nearest else Image.Resampling.BOX
    return np.asarray(Image.open(path).convert("L" if nearest else "RGB").resize(size, how))


# ---- 检验一：变亮方向 ----
def one_direction(log, bright, others, mask):
    """返回 (理论方向, 实测方向, 偏差, 坑外光照的平滑程度)，方向的单位是度。背景只用坑外一圈像素拟合。"""
    y, x = np.where(mask)
    cy, cx, radius = y.mean(), x.mean(), np.sqrt(len(y) / np.pi)
    if len(y) < 60 or min(cy, cx, log.shape[0] - 1 - cy, log.shape[1] - 1 - cx) < 1.9 * radius:
        return None
    window = np.s_[int(max(0, cy - 2 * radius)):int(cy + 2 * radius) + 1, int(max(0, cx - 2 * radius)):int(cx + 2 * radius) + 1]
    gy, gx = np.mgrid[:log.shape[0], :log.shape[1]][(slice(None), *window)]
    x, y = (gx - cx) / radius, (gy - cy) / radius
    r, good = np.hypot(x, y), ~bright[window]
    ring, hole = (r > 1.05) & (r < 1.9), r < 1
    use = ring & good & ~others[window]
    if use.sum() < 0.7 * ring.sum() or (hole & good).sum() < 0.97 * hole.sum():
        return None
    terms = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)
    outside = log[window][use]
    k = np.linalg.lstsq(terms[use], outside, rcond=None)[0]
    smooth = 1 - (outside - terms[use] @ k).var() / max(outside.var(), 1e-9)  # 平滑曲面能解释坑外亮度变化的几成
    change, weight = (log[window] - terms @ k)[hole & good], np.exp(-r[hole & good] ** 2 / 2 / 0.45 ** 2)
    change = change - np.average(change, weights=weight)
    theory = np.degrees(np.arctan2(-k[2], -k[1]))
    seen = np.degrees(np.arctan2((weight * change * y[hole & good]).sum(), (weight * change * x[hole & good]).sum()))
    return theory, seen, (seen - theory + 180) % 360 - 180, smooth


def prepare(picture, marks, across=640):
    """返回横向 across 个像素的对数亮度、过曝的地方、每个坑的范围和所有坑的范围。"""
    width, height = Image.open(picture).size
    size = (across, round(across * height / width))
    rgb = shrink(picture, size).astype(float)
    log, bright = np.log(ndi.gaussian_filter(rgb.mean(-1), 1.0) + 2), ndi.binary_dilation(rgb.max(-1) >= 250, iterations=2)
    masks = {k: shrink(p, size, True) > 0 for k, p in marks.items()}
    return log, bright, masks, ndi.binary_dilation(np.any(list(masks.values()), 0), iterations=4)


def directions(job):
    number, picture, marks = job
    log, bright, masks, dents = prepare(picture, marks)
    size, rng, rows = log.shape[::-1], np.random.default_rng(int(number)), []
    for k, mask in masks.items():
        found = one_direction(log, bright, dents & ~ndi.binary_dilation(mask, iterations=4), mask)
        if found:
            rows.append([number, k, "真坑", *(round(float(v), 1) for v in found[:3]), round(float(found[3]), 3)])
        y, x = np.where(mask)
        for _ in range(30):  # 对照：同样的范围，挪到没有坑的地方
            dy, dx = rng.integers(-300, 301, 2)
            if len(y) < 60 or y.min() + dy < 0 or x.min() + dx < 0 or y.max() + dy >= size[1] or x.max() + dx >= size[0]:
                continue
            moved = np.zeros_like(mask)
            moved[y + dy, x + dx] = True
            found = None if (moved & dents).any() else one_direction(log, bright, dents, moved)
            if found:
                rows.append([number, k, "没有坑", *(round(float(v), 1) for v in found[:3]), round(float(found[3]), 3)])
                break
    return rows


# ---- 检验二：只用仿真坑训练，找真坑 ----
class Photo:
    """接口和 Frame 一样。三个通道放同一张灰度图，训练和考试时只用中间那个。"""

    def __init__(self, picture, marks):
        width, height = Image.open(picture).size
        self.w, self.h = ACROSS, round(ACROSS * height / width)
        rgb = shrink(picture, (self.w, self.h)).astype(np.float32)
        clipped = np.asarray(Image.fromarray(np.uint8(255 * (np.asarray(Image.open(picture).convert("RGB")).max(-1) >= 250))).resize((self.w, self.h), Image.Resampling.BOX)) > 12
        self.masks = {k: shrink(p, (self.w, self.h), True) > 0 for k, p in marks.items()}
        self.cell_mm, self.back = 1.0, 8.0
        self.gy, self.gx = np.mgrid[:self.h, :self.w].astype(np.float32)
        metal = self.metal_area()
        self.usable = metal & ~ndi.binary_dilation(clipped)
        self.lit = np.stack([self.usable] * 3)
        self.light = np.where(self.lit, rgb.mean(-1), 0).astype(np.float32)
        self.field = np.stack([masked_blur(self.light[0], self.usable, 4.0)] * 3) if self.usable.any() else self.light
        self.to_edge = ndi.distance_transform_edt(np.pad(self.usable, 1))[1:-1, 1:-1]  # 照片边缘也算边
        self.zone = self.usable & (self.to_edge > 2)                                   # 只判断离边两格以上的地方
        self.dents = [tuple(np.array(np.where(m)).mean(1)[::-1]) for m in self.masks.values()] or [(-999, -999)]

    def metal_area(self):
        """用完整拍到的坑（至少 2 个）和参照图对齐，得到裸铝板的范围。"""
        here = {k: np.array(np.where(m)).mean(1)[::-1] for k, m in self.masks.items()
                if m.any() and not (m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())}
        if len(here) < 2:
            return np.zeros((self.h, self.w), bool)
        a = np.array([complex(*DENTS[k]) for k in here])
        b = np.array([complex(*v) for v in here.values()])
        turn = np.vdot(a - a.mean(), b - b.mean()) / np.vdot(a - a.mean(), a - a.mean())  # 平移、旋转加缩放
        if np.abs(b.mean() + turn * (a - a.mean()) - b).max() > 6:
            return np.zeros((self.h, self.w), bool)
        self.to_photo = lambda z: b.mean() + turn * (z - a.mean())  # 参照图坐标 -> 这张照片的格子
        corners = self.to_photo(np.array([complex(*c) for c in METAL]))
        inside = np.ones((self.h, self.w), bool)
        for p, q in zip(corners, np.roll(corners, -1)):
            inside &= ((q - p).conjugate() * (self.gx + 1j * self.gy - p)).imag / abs(q - p) > 5
        return inside

    def on_plate(self, values):
        """把照片上的一张图换算到板面坐标。"""
        z = self.to_photo(GRID[1] + 1j * GRID[0])
        if values.dtype == bool:
            return ndi.map_coordinates(values.astype(np.uint8), [z.imag, z.real], order=0) > 0
        return ndi.map_coordinates(values, [z.imag, z.real], order=1).astype(np.float16)


def simulator(photo, scramble=False):
    sim = (RandomLight if scramble else Simulator).__new__(RandomLight if scramble else Simulator)
    sim.frame, sim.channels = photo, (1,)
    sim.pits = np.array(photo.dents)
    away = np.min([np.hypot(photo.gx - x, photo.gy - y) for x, y in sim.pits], 0) > GUARD
    sim.away = away & ~ndi.binary_dilation(np.any(list(photo.masks.values()), 0), iterations=5) if photo.masks else away
    sim.usable = photo.usable
    back = masked_blur(photo.light[0], photo.usable, photo.back)
    r = np.where(photo.usable, photo.light[0] / np.maximum(back, 1e-3) - 1, 0)
    sim.texture = np.stack([np.sqrt(blur((r - blur(r, 3)) ** 2, 6)) + 1e-3] * 3)
    return sim


def sample(job):
    picture, marks, kind, seed = job
    photo, rng = Photo(picture, marks), np.random.default_rng(seed)
    sim = simulator(photo, "打乱" in kind)
    area = photo.zone & sim.away
    if area.sum() < 2000:
        return None
    light, label = sim.make(rng)
    x, yes, no = features(photo, light, (1,)), np.argwhere(area & (label == 1)), np.argwhere(area & (label == 0))
    no = no[rng.permutation(len(no))[:600]]
    spots = np.concatenate([yes, no])
    return x[spots[:, 0], spots[:, 1]], np.r_[np.ones(len(yes)), np.zeros(len(no))]


def fit(made, seed):
    made = [m for m in made if m]
    model = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0, random_state=seed)
    return model.fit(np.concatenate([a for a, _ in made]), np.concatenate([b for _, b in made]))


def examine(job):
    """返回每张照片的打分图、能判断的范围和看得清的真坑，都换算到板面坐标。"""
    number, picture, marks, exam = job
    photo = Photo(picture, marks)
    if photo.zone.sum() < 2000:
        return None
    x, heats = features(photo, photo.light, (1,)), {}
    each = 21 - 6  # 单通道时每个尺度的列数
    for kind, models in exam.items():
        if kind == "只看规律，不训练":
            heat = np.max(x[..., [each * i for i in range(4)]], -1)
        elif kind == "只看明暗反差":
            heat = np.max(np.abs(x[..., [each * i + 5 for i in range(4)]]), -1)
        else:
            heat = np.zeros((photo.h, photo.w))
            heat[photo.usable] = np.mean([m.predict_proba(x[photo.usable])[:, 1] for m in models], 0)
        heats[kind] = photo.on_plate(np.where(photo.usable, blur(heat.astype(np.float32), 0.8), 0))
    seen = {k: photo.on_plate(m) for k, m in photo.masks.items() if m.sum() >= 12 and (m & photo.zone).sum() >= 0.9 * m.sum()}
    every = ndi.binary_dilation(photo.on_plate(np.any(list(photo.masks.values()), 0)), iterations=5)
    return number, heats, photo.on_plate(photo.zone), seen, every


def grade(maps, allowed):
    """maps 的每一项是一次判断：(打分图, 能判断的范围, 真坑, 真坑周围)。返回各坑在每次判断里有没有查出。"""
    peaks = []
    for heat, zone, _, every in maps:
        heat = np.where(zone, heat, 0)
        peaks += heat[zone & ~every & (heat == ndi.maximum_filter(heat, 9)) & (heat > 0)].tolist()
    alarm = sorted(peaks, reverse=True)[int(allowed * len(maps))]
    return [{k: bool(np.where(zone, heat, 0)[m].max(initial=0) > alarm) for k, m in seen.items()} for heat, zone, seen, _ in maps]


def in_pairs(results, partners=1):
    """给每张照片配一张（或几张）灯位不同的：前后隔开 APART 张以上，而且至少有一个坑两张都看得清。"""
    rng, pairs = np.random.default_rng(0), []
    for i, a in enumerate(results):
        fits = (results[j] for j in rng.permutation(len(results)) if abs(i - j) >= APART and set(a[3]) & set(results[j][3])
                and (a[2] & results[j][2]).sum() > 0.5 * min(a[2].sum(), results[j][2].sum()))
        pairs += [(a, b) for b, _ in zip(fits, range(partners))]
    return pairs


def judge(pairs, kind):
    """每一对照片：各看各的（两次判断）和合判（一次判断），都只看两张都看得清的范围。"""
    shared = [({k: m for k, m in a[3].items() if k in b[3]}, a[2] & b[2], a[4] | b[4], a[1][kind].astype(float), b[1][kind].astype(float)) for a, b in pairs]
    return ([(h, zone, seen, every) for seen, zone, every, a, b in shared for h in (a, b)],
            [((a + b) / 2, zone, seen, every) for seen, zone, every, a, b in shared])


# ---- 误报落在哪里，两次拍摄差多少才有用 ----
def at_places(job):
    """在一张照片里找到板面上的这几处，按检验一的办法量方向。"""
    number, picture, marks, spots = job
    photo, found = Photo(picture, marks), []
    if not photo.usable.any():
        return found
    log, bright, _, dents = prepare(picture, marks)
    y, x = np.mgrid[:log.shape[0], :log.shape[1]]
    scale = log.shape[1] / ACROSS
    for name, spot in enumerate(spots):
        z = (photo.to_photo(complex(*spot)) + 0.5 + 0.5j) * scale - 0.5 - 0.5j
        mask = np.hypot(x - z.real, y - z.imag) < SPOT * scale * abs(photo.to_photo(1) - photo.to_photo(0))
        gap = None if (mask & dents).any() or mask.sum() < 60 else one_direction(log, bright, dents, mask)
        if gap:
            found.append((name, abs(gap[2])))
    return found


def repeats(pool, found, results, out):
    kind, allowed = KINDS[0], ALLOWED[0]
    alarms = []
    for _, heats, zone, _, every in results:
        heat = np.where(zone, heats[kind].astype(float), 0)
        top = zone & ~every & (heat == ndi.maximum_filter(heat, 9)) & (heat > 0)
        alarms += zip(heat[top], GRID[1][top], GRID[0][top])
    alarms = np.array(sorted(alarms, reverse=True)[:int(allowed * len(results)) + 1])[:, 1:]
    left, spots, count = np.arange(len(alarms)), [], []
    while len(left):   # 相距 30 个参照图像素（约 5 格）以内的，算同一处
        near = np.hypot(*(alarms[left][:, None] - alarms[left][None]).transpose(2, 0, 1)) < 30
        group = left[near[near.sum(1).argmax()]]
        if len(group) < 3:
            break
        spots.append(tuple(alarms[group].mean(0).round()))
        count.append(len(group))
        left = np.setdiff1d(left, group)
    print(f"{kind}，单张，平均每次误报 {allowed} 处：误报 {len(alarms)} 处，其中 {sum(count)} 处反复落在板上的 {len(spots)} 个位置")
    seen = [r for part in pool.map(at_places, [(n, *v, spots) for n, v in found.items()], chunksize=8) for r in part]
    rows = []
    for i, (spot, n) in enumerate(zip(spots, count)):
        gap = np.array([g for name, g in seen if name == i])
        rows.append([f"({spot[0]:.0f}, {spot[1]:.0f})", n, len(gap), round(gap.mean()), round(float(np.mean(gap <= 30)), 2)])
        print(f"  位置 {rows[-1][0]}：误报 {n} 次；全部照片里看清 {len(gap)} 次，方向平均差 {gap.mean():.0f} 度，30 度以内 {np.mean(gap <= 30):.0%}")
    with open(out / "direction.csv", encoding="utf-8-sig") as f:
        theory = {(r["照片"], int(r["坑号"])): float(r["理论方向_度"]) for r in csv.DictReader(f) if r["位置"] == "真坑"}
    pairs = in_pairs(results, 6)
    alone, both = (grade(maps, allowed) for maps in judge(pairs, kind))
    turned = np.array([(abs((theory[a[0], k] - theory[b[0], k] + 180) % 360 - 180), alone[2 * i][k], alone[2 * i + 1][k], both[i][k])
                       for i, (a, b) in enumerate(pairs) for k in both[i] if (a[0], k) in theory and (b[0], k) in theory])
    for low in range(0, 180, 45):
        pick = (turned[:, 0] >= low) & (turned[:, 0] < low + 45 + (low == 135))
        print(f"  两次的光照方向差 {low}～{low + 45} 度：{pick.sum()} 次，单张 {turned[pick, 1:3].mean():.0%}，合判 {turned[pick, 3].mean():.0%}")
    return ["板面位置", "误报次数", "全部照片里看清几次", "方向平均差_度", "30度以内"], rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["direction", "exam", "repeats"])
    parser.add_argument("--plates", default="data/plates-11.08-fulldata-split", help="解压后的文件夹")
    parser.add_argument("--out", default="results/plates")
    parser.add_argument("--work", default="work/plates", help="放打分图这类中间结果")
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    parser.add_argument("--train", type=int, default=100, help="每一折用几张照片造仿真坑")
    parser.add_argument("--plate", default=BARE, help="direction：看哪块板，比如 plate1b、plate3b 是喷漆的钢板")
    args = parser.parse_args()
    found, out = photos(args.plates, args.plate), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    maps_file = Path(args.work) / "exam.pkl"
    print(f"{len(found)} 张照片")
    with ProcessPoolExecutor(args.jobs) as pool:
        if args.what == "direction":
            rows = [r for part in pool.map(directions, [(n, *v) for n, v in found.items()], chunksize=8) for r in part]
            for dent in sorted({r[1] for r in rows}):
                gap = np.array([abs(r[5]) for r in rows if r[1] == dent and r[2] == "真坑"])
                if len(gap):
                    print(f"{dent} 号坑：看清 {len(gap)} 次，偏差中位 {np.median(gap):.0f} 度，30 度以内 {np.mean(gap <= 30):.0%}，"
                          f"150 度以上（反向）{np.mean(gap >= 150):.0%}")
            for kind in ("真坑", "没有坑"):
                gap = np.array([abs(r[5]) for r in rows if r[2] == kind])
                print(f"{kind}合计 {len(gap)} 次：平均差 {gap.mean():.0f} 度，中位 {np.median(gap):.0f} 度，30 度以内 {np.mean(gap <= 30):.0%}")
                even = np.array([r[6] >= SMOOTH for r in rows if r[2] == kind])
                for label, pick in ((f"平滑程度 {SMOOTH:.0%} 以上", even), ("其余", ~even)):
                    if pick.any():
                        print(f"  坑外光照{label}：{pick.sum()} 次，30 度以内 {np.mean(gap[pick] <= 30):.0%}")
            head = ["照片", "坑号", "位置", "理论方向_度", "实测方向_度", "偏差_度", "坑外光照平滑程度"]
        elif args.what == "repeats":
            head, rows = repeats(pool, found, pickle.loads(maps_file.read_bytes()), out)
        else:
            numbers = list(found)
            half = len(numbers) // 2   # 照片是连续拍的，前后各一半，免得训练和考试用到几乎相同的画面
            waiting = []
            for train, test in ((numbers[:half], numbers[half:]), (numbers[half:], numbers[:half])):
                pick = [train[i] for i in np.linspace(0, len(train) - 1, min(args.train, len(train))).astype(int)]
                exam = {k: None for k in KINDS}
                for kind in KINDS[:2]:
                    made = [list(pool.map(sample, [(*found[n], kind, 1000 * s + i) for i, n in enumerate(pick)])) for s in range(2)]
                    exam[kind] = [w.result() for w in [pool.submit(fit, m, s) for s, m in enumerate(made)]]
                waiting += [pool.submit(examine, (n, *found[n], exam)) for n in test]
            results = [r for r in (w.result() for w in waiting) if r]
            maps_file.parent.mkdir(parents=True, exist_ok=True)
            maps_file.write_bytes(pickle.dumps(results))
            pairs, rows = in_pairs(results), []
            print(f"能判断的照片 {len(results)} 张，配成 {len(pairs)} 对")
            for kind in KINDS:
                one = [(h[kind].astype(float), zone, seen, every) for _, h, zone, seen, every in results]
                alone, both = judge(pairs, kind)
                for way, maps in (("单张", one), ("配对的照片，各看各的", alone), ("配对的照片，两张合判", both)):
                    for allowed in ALLOWED:
                        found = grade(maps, allowed)
                        hits = {k: [f[k] for f in found if k in f] for k in sorted(DENTS)}
                        every_one = [h for v in hits.values() for h in v]
                        rows.append([kind, way, allowed, round(float(np.mean(every_one)), 3), len(every_one), *(f"{sum(v)}/{len(v)}" for v in hits.values())])
                        print(f"{kind}，{way}，平均每次误报 {allowed} 处：查出 {np.mean(every_one):.0%}（{sum(every_one)}/{len(every_one)}），各坑 {rows[-1][5:]}")
            head = ["组别", "怎么判断", "平均每次误报", "查出比例", "真坑总次数", *(f"{k}号坑" for k in sorted(DENTS))]
    with open(out / f"{args.what}{'' if args.plate == BARE else '_' + args.plate}.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(head)
        writer.writerows(rows)


if __name__ == "__main__":
    main()
