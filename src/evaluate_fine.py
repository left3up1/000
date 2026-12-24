"""细网格 AI 的考试：把课题方案里 9 种钢球压出的小坑放进真实照片，看能查出多少，同时数误报。

报警线只由旧照片 steel_a 决定：最多允许 1 处误报（已知的 3 个大坑附近不算）。
steel_a 用交叉验证的模型，steel_b 用只在 steel_a 上训练的模型。
"""
import argparse
import csv
import json
import os
import pickle
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

import fine
from frames import carry
from train_fine import SEEDS, folds

BALLS, DEPTHS = (5, 10, 20), (0.02, 0.05, 0.10)  # 钢球直径和压入深度，mm
ALLOWED = 1  # 旧照片上允许几处误报


def load_models(work):
    with open(Path(work) / "fine" / "models.pkl", "rb") as f:
        return pickle.load(f)


def judge(name, frame, points, x, models):
    """每个可疑点是坑的把握，0～1。"""
    if name != "steel_a":
        return np.mean([m.predict_proba(x)[:, 1] for m in models["whole"]], 0)
    score = np.zeros((SEEDS, len(points)))
    for seed in range(SEEDS):
        part = folds(frame, points, seed)
        for k in range(4):
            if (part == k).any():
                score[seed, part == k] = models["parts"][seed][k].predict_proba(x[part == k])[:, 1]
    return score.mean(0)


def press_all(frame, name, rng, each):
    """9 种小坑各压 each 个，返回亮度图和坑的清单 (x, y, 钢球, 深度, 坑口直径)。"""
    light, placed = frame.light.copy(), []
    spots = np.argwhere(frame.usable & (frame.to_edge >= 15) & fine.away_from_known(frame, name))
    for ball, depth in [(b, d) for b in BALLS for d in DEPTHS] * each:
        mark, radius = fine.ball_mark(ball, depth)
        for _ in range(5000):
            y, x = spots[rng.integers(len(spots))]
            if any(np.hypot(x - a, y - b) < 26 for a, b, *_ in placed):
                continue
            x, y = x + rng.uniform(-0.5, 0.5), y + rng.uniform(-0.5, 0.5)
            if fine.press(frame, light, x, y, mark, radius):
                placed.append((x, y, ball, depth, 2 * radius))
                break
    return fine.expose(frame, light), placed


def caught(points, score, alarm, pit, cell_mm):
    near = np.hypot(points[:, 0] - pit[0], points[:, 1] - pit[1]) <= max(2.5, 0.6 * pit[4] / cell_mm)
    return bool(near.any() and score[near].max() >= alarm)


def alarm_from(score, allowed=ALLOWED):
    top = np.sort(score)[::-1]
    return float((top[allowed - 1] + top[allowed]) / 2)


def both_positions(models, folder, turns, each):
    """同一块板的两张照片合起来判断：同一处的把握取平均。返回每种坑 [合起来, 只看旧照片, 只看新照片, 总数]。"""
    one, two = fine.load("steel_a", folder), fine.load("steel_b", folder)
    (wy, wx), _, _ = carry("steel_b", "steel_a", two, one)
    inside = (wy > 15) & (wx > 15) & (wy < two.h - 16) & (wx < two.w - 16)
    safe_two = two.usable & (two.to_edge >= 15)
    ok = one.usable & (one.to_edge >= 15) & fine.away_from_known(one, "steel_a") & inside
    ok[ok] = safe_two[np.round(wy[ok]).astype(int), np.round(wx[ok]).astype(int)]
    spots = np.argwhere(ok)

    def look(name, frame, light):
        points, _, x = fine.scan(frame, light)
        return points, judge(name, frame, points, x, models)

    def best_near(points, score, x, y, radius):
        near = np.hypot(points[:, 0] - x, points[:, 1] - y) <= radius
        return float(score[near].max()) if near.any() else 0.0

    # 原照片上的误报：两张照片的可疑点都要算，哪怕另一张的同一处没有反应
    (ay, ax), _, _ = carry("steel_a", "steel_b", one, two)
    (pa, sa), (pb, sb) = look("steel_a", one, one.light), look("steel_b", two, two.light)
    places = [((x, y), (s + best_near(pb, sb, wx[y, x], wy[y, x], 5)) / 2) for (x, y), s in zip(pa, sa) if ok[y, x]]
    for (x, y), s in zip(pb, sb):
        u, v = ax[y, x], ay[y, x]
        if 0 <= u < one.w - 1 and 0 <= v < one.h - 1 and ok[int(round(v)), int(round(u))]:
            places.append(((u, v), (s + best_near(pa, sa, u, v, 5)) / 2))
    false = []
    for (x, y), s in sorted(places, key=lambda c: -c[1]):  # 同一处只算一次
        if all(np.hypot(x - a, y - b) > 5 for (a, b), _ in false):
            false.append(((x, y), s))
    line = alarm_from(np.array([s for _, s in false]))
    print("合判后原照片上最高的几个分数：", [round(float(s), 2) for _, s in false[:5]])
    tally = {}
    for turn in range(turns):
        rng, light_a, light_b, placed = np.random.default_rng(177 + turn), one.light.copy(), two.light.copy(), []
        for ball, depth in [(b, d) for b in BALLS for d in DEPTHS] * each:
            mark, radius = fine.ball_mark(ball, depth)
            for _ in range(5000):
                y, x = spots[rng.integers(len(spots))]
                if any(np.hypot(x - a, y - b) < 26 for a, b, *_ in placed):
                    continue
                if fine.press(one, light_a, x, y, mark, radius) and fine.press(two, light_b, wx[y, x], wy[y, x], mark, radius):
                    placed.append((x, y, ball, depth, 2 * radius))
                    break
        (qa, ta), (qb, tb) = look("steel_a", one, fine.expose(one, light_a)), look("steel_b", two, fine.expose(two, light_b))
        for x, y, ball, depth, opening in placed:
            reach = max(2.5, 0.6 * opening / one.cell_mm)
            a, b = best_near(qa, ta, x, y, reach), best_near(qb, tb, wx[y, x], wy[y, x], reach)
            t = tally.setdefault((ball, depth, round(float(opening), 2)), [[], [], 0])
            t[0].append(a)
            t[1].append(b)
            t[2] += 1
    return line, tally, len(spots) * one.cell_mm ** 2 / 100


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data")
    parser.add_argument("--work", default="work")
    parser.add_argument("--out", default="results")
    parser.add_argument("--frames", nargs="+", default=["steel_a", "steel_b"])
    parser.add_argument("--maps", type=int, default=2, help="每张照片压几轮")
    parser.add_argument("--each", type=int, default=16, help="每轮每种坑压几个")
    parser.add_argument("--pair", action="store_true", help="再测两张照片合起来判断")
    parser.add_argument("--blur", type=float, help="改用别的镜头模糊（同色像素），看结果稳不稳；真实照片实测约 0.15～0.48")
    parser.add_argument("--distance", type=float, help="改用别的等效距离（mm），默认 372；按镜头焦距反推是 394")
    args = parser.parse_args()
    fine.LENS_BLUR, fine.EFFECTIVE_MM = args.blur or fine.LENS_BLUR, args.distance or fine.EFFECTIVE_MM
    tag = (f"_blur{args.blur:g}" if args.blur else "") + (f"_distance{args.distance:g}" if args.distance else "")
    models, out = load_models(args.work), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    old = fine.load("steel_a", args.data)
    points, strength, x = fine.scan(old, old.light)
    clear = fine.away_from_known(old, "steel_a")[points[:, 1], points[:, 0]]
    ai_line, plain_line = alarm_from(judge("steel_a", old, points, x, models)[clear]), alarm_from(strength[clear])
    (out / "alarm_fine.json").write_text(json.dumps({"alarm": round(ai_line, 3), "strength": round(plain_line, 3)}), encoding="utf-8")
    print(f"报警线：AI {ai_line:.3f}，只看物理规律 {plain_line:.2f}")
    if args.pair:
        line, tally, area = both_positions(models, args.data, args.maps, args.each)
        print(f"两张合起来：报警线 {line:.3f}（两张都看得清的 {area:.0f} 平方厘米里最多 {ALLOWED} 处误报）")
        rows, total = [], np.zeros(4, int)
        for (ball, depth, opening), (a, b, n) in sorted(tally.items(), key=lambda v: (v[0][1], v[0][0])):
            a, b = np.array(a), np.array(b)
            found = [int(((a + b) / 2 >= line).sum()), int((a >= ai_line).sum()), int((b >= ai_line).sum()), n]
            total += np.array(found) * (depth >= 0.05)
            rows.append([ball, depth, opening, *found])
            print(f"  钢球 {ball} mm 深 {depth:.2f} mm 坑口 {opening:.2f} mm：合起来 {found[0]}/{n}，只看旧照片 {found[1]}/{n}，只看新照片 {found[2]}/{n}")
        print(f"  主指标（深 0.05 mm 以上）：合起来 {total[0]}/{total[3]}，只看旧照片 {total[1]}/{total[3]}，只看新照片 {total[2]}/{total[3]}")
        with open(out / f"small_pits_ai_pair{tag}.csv", "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["钢球_mm", "深度_mm", "坑口_mm", "两张合起来", "只看旧照片", "只看新照片", "总数"])
            writer.writerows(rows)
        return
    rows = []
    for name in args.frames:
        frame = fine.load(name, args.data)
        points, strength, x = fine.scan(frame, frame.light)
        clear = fine.away_from_known(frame, name)[points[:, 1], points[:, 0]]
        score = judge(name, frame, points, x, models)
        area = frame.usable.sum() * frame.cell_mm ** 2 / 100
        print(f"{name}：原照片报警 AI {(score[clear] >= ai_line).sum()} 处，物理规律 {(strength[clear] >= plain_line).sum()} 处（{area:.0f} 平方厘米）")
        tally = {}
        for turn in range(args.maps):
            light, pits = press_all(frame, name, np.random.default_rng(77 + turn), args.each)
            points, strength, x = fine.scan(frame, light)
            score = judge(name, frame, points, x, models)
            for pit in pits:
                t = tally.setdefault((pit[2], pit[3], round(float(pit[4]), 2)), [0, 0, 0])
                t[0] += caught(points, score, ai_line, pit, frame.cell_mm)
                t[1] += caught(points, strength, plain_line, pit, frame.cell_mm)
                t[2] += 1
        for (ball, depth, opening), (ai, plain, total) in sorted(tally.items(), key=lambda v: (v[0][1], v[0][0])):
            rows.append([name, ball, depth, opening, ai, plain, total])
            print(f"  钢球 {ball} mm 深 {depth:.2f} mm 坑口 {opening:.2f} mm：AI {ai}/{total}，物理规律 {plain}/{total}", flush=True)
        main_set = [r for r in rows if r[0] == name and r[2] >= 0.05]
        print(f"  主指标（深 0.05 mm 以上）：AI {sum(r[4] for r in main_set)}/{sum(r[6] for r in main_set)}，物理规律 {sum(r[5] for r in main_set)}/{sum(r[6] for r in main_set)}")
    with open(out / f"small_pits_ai_{'_'.join(args.frames)}{tag}.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["照片", "钢球_mm", "深度_mm", "坑口_mm", "AI查出", "物理规律查出", "总数"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
