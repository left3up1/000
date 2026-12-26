"""找坑：粗网格查宽而浅的坑，细网格查 1～3 mm 的小坑，列出位置、把握、估算的宽度和深度。

先跑 train.py 和 evaluate.py；要查小坑，再跑 train_fine.py 和 evaluate_fine.py。

已登记的照片：python src/detect.py --data data --frame aluminium
新照片：python src/detect.py --raw 新图.raw --bits 12 --outline "600,1000 2500,1000 2500,2900 600,2900"

同一块板换个位置再拍一张，可以两张合起来判断。先跑 fuse.py 和 evaluate_fine.py --pair，存下合判的报警线。
已登记的照片：python src/detect.py --frame steel_a --frame2 steel_b
新照片：第二张用 --raw2 和 --outline2，再用 --marks 和 --marks2 说明两张怎么对上。它们是板上同样的两个点
在两张照片里的位置，离得越远越准，最好是左上角和右上角，先后要一致。
两张都看得清的地方合判，只有一张看得清的地方按那一张判断。

不知道坐标，就先加 --preview，把原始图转成能打开的图片。
"""
import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

os.environ.setdefault("OMP_NUM_THREADS", "1")  # 每个进程只用一个核，几个进程才不会互相抢
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

import fine
from evaluate import load_models
from evaluate_fine import load_models as load_fine_models
from frames import FINE, FRAMES, HEIGHT, WIDTH, Frame, align, find_file, find_peaks, move, outline_mask, read_raw
from fuse import combine, merge_points, within
from measure import size_and_depth
from physics import features
from train import CHANNELS, candidates, score_map

SAME = 60  # 相距不到这么多原图像素（约 8 mm）算同一处，和 ranks_of_pits() 认真坑的范围一样
TOGETHER, FIRST, SECOND = "两张合判", "只有第一张看得清", "只有第二张看得清"


class Photo(NamedTuple):
    name: str
    path: str
    bits: int
    outline: list
    size: tuple
    marks: list  # 两张合判时的两个对位点，原图像素


class Spot(NamedTuple):
    """一处候选，位置是（第一张照片的）原图像素。后三项只有两张合判时才有。"""
    x: float
    y: float
    score: float
    alarm: bool
    basis: str = ""
    first: float = None   # 只看第一张的分数
    second: float = None  # 只看第二张的分数


def near(spot, others, reach):
    """others 里第一个和 spot 相距不到 reach 的报警排第几，没有就是 None。"""
    return next((i for i, s in enumerate(others, 1) if s.alarm and np.hypot(s.x - spot.x, s.y - spot.y) <= reach), None)


def only_one(spot, line):
    """两张都看得清，却只有一张过了单张的报警线 line，合判没有报警。多半是误报，也可能是两张没对准。"""
    return spot.basis == TOGETHER and not spot.alarm and max(spot.first, spot.second) >= line


# ---- 看照片 ----
def look_wide(photo, work):
    """粗网格，和它的热力图。"""
    frame = Frame(photo.path, photo.bits, photo.outline, photo.size)
    x = features(frame, frame.light, CHANNELS["rgb"])
    return frame, np.mean([score_map(m, x, frame.usable) for _, m in load_models(work, "rgb")], 0)


def look_tiny(photo, work):
    """细网格，和它的 (可疑点, 把握)。"""
    frame = Frame(photo.path, photo.bits, photo.outline, photo.size, cell=FINE)
    points, _, x = fine.scan(frame, frame.light)
    score = np.mean([m.predict_proba(x)[:, 1] for m in load_fine_models(work)["whole"]], 0) if len(points) else np.zeros(0)
    return frame, (points, score)


def alone(seen, lines):
    """只看一张照片，返回宽坑和小坑的候选。"""
    frame, heat, frame_fine, found = seen
    wide = [Spot(x, y, s, s >= lines["宽"]) for x, y, s in candidates(frame, heat, frame.usable)]
    tiny = [Spot(*frame_fine.to_raw(x, y), float(s), bool(s >= lines["小"])) for (x, y), s in zip(*found)] if found else []
    return wide, tiny


def together(seen, marks, lines, top):
    """两张照片合起来看，返回宽坑和小坑的候选，坐标都在第一张照片上。"""
    (frame, heat, fine1, found1), (frame2, heat2, fine2, found2) = seen
    (wide1, tiny1), (wide2, tiny2) = (alone(s, lines) for s in seen)

    def rest(spots, only1, only2, grid, both, reach):
        """补上只有一张看得清的地方，按那一张单独判断；和已经报警的是同一处就不再列。"""
        more, taken = [], [s for s in spots if s.alarm]
        for s, basis in [(s, FIRST) for s in only1] + [(s, SECOND) for s in only2]:
            if basis == FIRST:
                s = s._replace(basis=basis, first=s.score)
            else:
                x, y = move(s.x, s.y, marks[1], marks[0])
                s = s._replace(x=float(x), y=float(y), basis=basis, second=s.score)
            if within(both, *grid.to_cell((s.x, s.y))) or near(s, taken, reach):
                continue
            more.append(s)
            if s.alarm:
                taken.append(s)
        return spots + more

    merged, both, (a, b) = combine(frame, frame2, heat, heat2, align(marks[1], marks[0], frame2, frame)[0])
    wide = [Spot(*frame.to_raw(x, y), s, s >= lines["宽合判"], TOGETHER, float(a[y, x]), float(b[y, x])) for x, y, s in find_peaks(merged, both)]
    wide, tiny = rest(wide, wide1, wide2, frame, both, SAME), []
    if found1:
        there, back = align(marks[1], marks[0], fine2, fine1)[0], align(marks[0], marks[1], fine1, fine2)[0]
        clear, clear2 = (f.usable & (f.to_edge >= 4) for f in (fine1, fine2))  # 和 fine.scan() 挑可疑点的范围一样
        both = clear & (ndi.map_coordinates(clear2.astype(float), there, order=1) > 0.9)
        for x, y, s, a, b in merge_points(found1, found2, there, back, both):
            if len(tiny) >= top and s < min(lines["小合判"], lines["小"] / 2):  # 再往下，合判和单张都不会报警
                break
            tiny.append(Spot(*fine1.to_raw(x, y), s, s >= lines["小合判"], TOGETHER, a, b))
        tiny = rest(tiny, tiny1, tiny2, fine1, both, 10)
    return wide, tiny


def mismatch(one, two):
    """两张照片的对位点有没有明显点错。有就返回一句说明，没有返回 None。"""
    far = [abs(complex(*b) - complex(*a)) for a, b in (one.marks, two.marks)]
    if min(far) < 1 or abs(far[1] / far[0] - 1) > 0.03:
        return f"两个对位点的距离，第一张是 {far[0]:.0f} 像素，第二张是 {far[1]:.0f} 像素。同一台相机、同样高度，应该几乎一样"
    outline = np.array(two.outline, float) * np.array([WIDTH, HEIGHT]) / np.array(two.size)
    plate, moved = outline_mask(one.outline, one.size), outline_mask(np.stack(move(*outline.T, two.marks, one.marks), 1), (WIDTH, HEIGHT))
    share = (plate & moved).sum() / min(plate.sum(), outline_mask(two.outline, two.size).sum())
    if share < 0.7:
        return f"按这两个点对上以后，两张照片里的钢板只重合 {share:.0%}"
    return None


@lru_cache(2)
def planes_of(path, bits):
    return read_raw(path, bits)


def size_job(photo, xy):
    return size_and_depth(*planes_of(photo.path, photo.bits), xy)


# ---- 命令行 ----
def coordinates(text):
    """把 "600,1000 2500,1000" 读成坐标，中文逗号也认。"""
    return [(float(x), float(y)) for x, y in (p.split(",") for p in text.replace("，", ",").split())]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data")
    parser.add_argument("--work", default="work")
    parser.add_argument("--out", default="results")
    parser.add_argument("--frame", choices=list(FRAMES))
    parser.add_argument("--raw", help="新的原始图")
    parser.add_argument("--bits", type=int, choices=[8, 12], default=12)
    parser.add_argument("--outline", type=coordinates, help='钢板轮廓的顶点，原图像素，例如 "600,1000 2500,1000 2500,2900 600,2900"')
    parser.add_argument("--marks", type=coordinates, help='两张合判用：板上两个点的位置，原图像素，例如 "547,1035 2517,1037"')
    parser.add_argument("--frame2", choices=list(FRAMES), help="两张合判的第二张，已登记的照片")
    parser.add_argument("--raw2", help="两张合判的第二张，新的原始图")
    parser.add_argument("--outline2", type=coordinates, help="第二张里钢板轮廓的顶点")
    parser.add_argument("--marks2", type=coordinates, help="--marks 的那两个点在第二张里的位置，先后一致")
    parser.add_argument("--top", type=int, default=10, help="至少列出几个候选")
    parser.add_argument("--preview", action="store_true", help="不找坑，只把原始图转成 JPG 放进 --work，用来量坐标")
    args = parser.parse_args()
    out, work = Path(args.out), Path(args.work)

    def photo(n):
        frame, raw, outline, marks = (getattr(args, k + n) for k in ("frame", "raw", "outline", "marks"))
        if frame:
            info = FRAMES[frame]
            return Photo(frame, str(find_file(args.data, info["file"])), info["bits"], info["outline"], info["size"], marks or info.get("corners"))
        if raw and (outline or args.preview):
            return Photo(Path(raw).stem, raw, args.bits, outline, (WIDTH, HEIGHT), marks)
        parser.error(f"请给 --frame{n}，或者同时给 --raw{n} 和 --outline{n}")

    def line(name, maker, spare=None):
        """读报警线：先在 --out 里找，再到 results/ 里找。"""
        for folder in (out, Path("results")):
            if (folder / name).exists():
                return json.loads((folder / name).read_text(encoding="utf-8"))["alarm"]
        if spare is None:
            parser.error(f"还没有报警线 {name}，先跑 python src/{maker}")
        return spare

    photos = [photo("")] + ([photo("2")] if args.frame2 or args.raw2 else [])
    if args.preview:
        work.mkdir(parents=True, exist_ok=True)
        for p in photos:
            planes, _ = read_raw(p.path, p.bits)
            bright = np.clip(np.moveaxis(planes, 0, -1) / np.percentile(planes, 99.5), 0, 1) ** (1 / 2.2)
            Image.fromarray(np.uint8(bright * 255)).resize((WIDTH, HEIGHT)).save(work / f"{p.name}.jpg", quality=90)
            print("已保存", work / f"{p.name}.jpg", "，图上的像素坐标就是原图坐标")
        return
    pair = len(photos) == 2
    if pair and any(len(p.marks or []) != 2 for p in photos):
        parser.error("两张合判要知道怎么对上，请用 --marks 和 --marks2 各给两个点；只有 steel_a 和 steel_b 已经登记过，可以不给")
    if pair and (wrong := mismatch(*photos)):
        parser.error(f"两张照片对不上，请检查对位点的位置和先后。{wrong}")
    if not load_models(work, "rgb"):
        parser.error(f"{args.work}/ 里没有模型，先跑 python src/train.py")
    lines = {"宽": line("alarm.json", "evaluate.py", 0.84)}
    small = (work / "fine" / "models.pkl").exists() and any((f / "alarm_fine.json").exists() for f in (out, Path("results")))
    if small:
        lines["小"] = line("alarm_fine.json", "evaluate_fine.py")
    if pair:
        lines["宽合判"] = line("alarm_pair.json", "fuse.py")
        if small:
            lines["小合判"] = line("alarm_fine_pair.json", "evaluate_fine.py --pair")

    with ProcessPoolExecutor() as pool:
        views = [[pool.submit(f, p, work) for f in (look_wide, look_tiny)[:1 + small]] for p in photos]  # 两套网格、两张照片同时算
        seen = [(*[v for view in mine for v in view.result()], None, None)[:4] for mine in views]
        marks = [p.marks for p in photos]
        wide, tiny = together(seen, marks, lines, args.top) if pair else alone(seen[0], lines)
        wide, tiny = ([s for i, s in enumerate(sorted(spots, key=lambda s: (not s.alarm, -s.score)))
                       if i < args.top or s.alarm or only_one(s, single)] for spots, single in ((wide, lines["宽"]), (tiny, lines.get("小"))))

        def elsewhere(s):
            """同一处在第二张照片里的位置。"""
            return tuple(float(v) for v in move(s.x, s.y, *marks))

        # 宽度和深度只量报警的宽坑，每个约几秒；两张都看得清就各量一次，取平均
        jobs = [(i, p, (s.x, s.y) if p is photos[0] else elsewhere(s)) for i, s in enumerate(wide) if s.alarm
                for p, hidden in zip(photos, (SECOND, FIRST)) if s.basis != hidden]
        sizes = {}
        for (i, *_), found in zip(jobs, pool.map(size_job, [j[1] for j in jobs], [j[2] for j in jobs])):
            sizes.setdefault(i, []).append(found)

    def average(i, k, digits):
        values = [found[k] for found in sizes.get(i, []) if found[k] is not None]
        return round(float(np.mean(values)), digits) if values else ""

    rows = []
    for kind, spots, single in (("宽而浅", wide, lines["宽"]), ("小坑", tiny, lines.get("小"))):
        for i, s in enumerate(spots, 1):
            same = near(s, wide, SAME) if kind == "小坑" and s.alarm else None
            word = f"和宽坑 {same} 同一处" if same else "是" if s.alarm else "只有一张报警" if only_one(s, single) else ""
            row = [kind, i, round(s.x), round(s.y), round(s.score, 2), word]
            row += [average(i - 1, 0, 1), average(i - 1, 1, 2)] if kind == "宽而浅" else ["", ""]
            if pair:
                row += [s.basis, *(round(v) for v in elsewhere(s)), *("" if v is None else round(v, 2) for v in (s.first, s.second))]
            rows.append(row)
    head = ["类别", "排名", "x", "y", "分数", "报警", "估算宽度_mm", "估算深度_mm"]
    if pair:
        head += ["依据", "第二张x", "第二张y", "第一张分数", "第二张分数"]
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"candidates_{'_'.join(p.name for p in photos)}.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(head)
        writer.writerows(rows)
    print("\t".join(head))
    for row in rows:
        print("\t".join(str(v) for v in row))
    words = [r[5] for r in rows]
    print(f"共报警 {words.count('是')} 处，粗细两套网格都报的只算一处。报警线：宽坑 {lines['宽']}，小坑 {lines.get('小', '没有训练，没有查')}"
          + (f"；合判时宽坑 {lines['宽合判']}" + (f"，小坑 {lines['小合判']}" if small else "") if pair else "") + "。")
    if "只有一张报警" in words:
        print(f"另有 {words.count('只有一张报警')} 处只有一张报警，合判没过线。多半是误报；如果本该有坑，先检查对位点有没有点准。")
    print(coverage([s[0] for s in seen], marks))
    print("宽度和深度只对报警的宽坑估算，估不准的留空。")


def coverage(frames, marks):
    """一句话说明板面有多少能判断。暗处和过曝处不判断，要换位置补拍。"""
    one, area = frames[0], frames[0].cell_mm ** 2 / 100
    if len(frames) == 1:
        return f"照明够亮、能判断的区域约 {one.usable.sum() * area:.0f} 平方厘米，占照片里板面的 {one.usable.sum() / one.plate.sum():.0%}。"
    two, back = frames[1], align(marks[0], marks[1], frames[0], frames[1])[0]
    on_one, plate_one = (ndi.map_coordinates(m.astype(float), back, order=1) > 0.5 for m in (one.usable, one.plate))
    both, every = (two.usable & on_one).sum(), one.usable.sum() + (two.usable & ~on_one).sum()
    return (f"能判断的区域约 {every * area:.0f} 平方厘米，占两张照片里板面的 {every / (one.plate.sum() + (two.plate & ~plate_one).sum()):.0%}；"
            f"其中 {both * area:.0f} 平方厘米两张都看得清，用的是合判。")


if __name__ == "__main__":
    main()
