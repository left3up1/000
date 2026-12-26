"""用合成照片检查整条流程，不需要真实照片，约一分钟：

  python -m unittest discover tests

照片里是同一块小钢板的两个位置，坑的位置和大小都已知。先按 README 的顺序训练、定报警线，再逐项检查。
只能说明代码没有坏，不能说明真实照片上查得准不准。
"""
import contextlib
import csv
import importlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest import mock

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
import numpy as np
from PIL import Image

from evaluate import weakest_and_strongest
from fake_photos import paint
from frames import FRAMES, HEIGHT, WIDTH, move, read_raw
from measure import size_and_depth

# 钢板 1000 x 800 原图像素（约 136 x 109 mm）。第二张照片里挪了位置，转了 1.5 度
LONG, TURN = 1000, np.radians(-1.5)
MARKS = ([(1000, 800), (1000 + LONG, 800)], [(1300, 1100), (float(1300 + LONG * np.cos(TURN)), float(1100 + LONG * np.sin(TURN)))])
PITS = [(260, 260, 9.0, 0.13), (440, 430, 8.0, 0.12), (580, 200, 9.0, 0.14)]  # 两张都看得清的真坑：板上位置、宽度和深度 mm
DARK = (900, 680, 8.5, 0.13)   # 第一张里太暗、只有第二张看得清的坑
GHOST = (650, 500, 8.0, 0.12)  # 只在第二张里有的明暗，模拟偶然的误报
SMALL = (300, 560, 10, 0.05)   # 10 mm 钢球压 0.05 mm 深的小坑
# 两张照片里红绿蓝光斑的中心（板上位置）、半径、最亮、最暗
LIGHTS = ([(120, 430, 150, 170, 5), (360, 120, 150, 170, 5), (520, 430, 150, 170, 5)],
          [(400, 600, 170, 170, 5), (600, 260, 170, 170, 5), (840, 440, 170, 170, 5)])


def at(photo, x, y):
    """板上的位置换到第几张照片的原图像素。"""
    return tuple(float(v) for v in move(x, y, [(0, 0), (LONG, 0)], MARKS[photo]))


def draw(folder):
    """画两张照片，返回用来替换 FRAMES 的登记表。"""
    info = {}
    for photo, (name, file, bits) in enumerate((("steel_a", "one.raw", 8), ("steel_b", "two.raw", 12))):
        info[name] = dict(file=file, bits=bits, size=(WIDTH, HEIGHT), corners=MARKS[photo], pits=[at(photo, *p[:2]) for p in PITS],
                          outline=[at(photo, x, y) for x, y in ((8, 8), (992, 8), (992, 792), (8, 792))])
        paint(folder / file, info[name], [(*at(photo, x, y), *rest) for x, y, *rest in LIGHTS[photo]],
              [(*at(photo, x, y), w, d) for x, y, w, d in [*PITS, DARK, *[GHOST] * photo]], [(*at(photo, *SMALL[:2]), *SMALL[2:])], seed=photo)
    return info


def run(info, script, *words):
    """像在命令行里一样跑 src/ 里的一个脚本，返回它打印的内容。照片换成 info 里登记的合成照片。"""
    said = io.StringIO()
    # evaluate.py 里的现有算法最慢，又和这里要查的无关，跳过
    skip = mock.patch("evaluate.baseline_candidates", return_value=[]) if script == "evaluate" else contextlib.nullcontext()
    with mock.patch.dict(FRAMES, info, clear=True), mock.patch.object(sys, "argv", [script, *map(str, words)]), skip, contextlib.redirect_stdout(said):
        importlib.import_module(script).main()
    return said.getvalue()


def together(info, *jobs):
    """几个互不依赖的脚本同时跑，返回各自打印的内容。"""
    with ProcessPoolExecutor() as pool:
        return [f.result() for f in [pool.submit(run, info, *job) for job in jobs]]


def table(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def text(points):
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in points)


class Pipeline(unittest.TestCase):
    """从训练到找坑，按 README 的顺序走一遍，再检查结果。"""

    @classmethod
    def setUpClass(cls):
        folder = cls.folder = Path(tempfile.mkdtemp())
        cls.addClassCleanup(shutil.rmtree, folder)
        info, out = draw(folder), folder / "out"
        cls.info, cls.out = info, out
        plain, few = ["--data", folder, "--work", folder / "work"], ["--maps", 1, "--each", 1]
        cls.base = base = [*plain, "--out", out]
        together(info, *[("train_fine", *plain, "--make", n) for n in range(4)])
        together(info, ("train_fine", *plain, "--fit"), ("train", *plain, "--seeds", 0), ("train", *plain, "--seeds", 1))
        cls.fused, *_ = together(info, ("fuse", *base), ("evaluate", *base), ("evaluate_fine", *base, *few),
                                 ("evaluate_fine", *plain, "--out", folder / "pair", "--pair", *few),
                                 ("evaluate_fine", *plain, "--out", folder / "blur", "--frames", "steel_b", "--blur", 0, "--maps", 0))
        for name in ("alarm_fine.json", "alarm_fine_pair.json"):  # 小钢板上训练的细网格太弱，它自己定的报警线没有意义，固定用 0.5
            self_made = json.loads((folder / "pair" / name).read_text(encoding="utf-8"))["alarm"]
            assert 0 <= self_made <= 1, name
            (out / name).write_text(json.dumps({"alarm": 0.5}), encoding="utf-8")
        one = info["steel_a"]
        cls.one, cls.both, _ = together(
            info, ("detect", *base, "--frame", "steel_a"), ("detect", *base, "--frame", "steel_a", "--frame2", "steel_b"),
            ("detect", *base, "--frame", "steel_b", "--raw2", folder / "one.raw", "--bits", 8, "--outline2", text(one["outline"]), "--marks2", text(one["corners"])))

    def rows(self, *photos):
        return table(self.out / f"candidates_{'_'.join(photos)}.csv")

    def near(self, rows, photo, spot, kind="宽而浅"):
        """离板上某处 8 mm 以内、分数最高的候选。"""
        x, y = at(photo, *spot[:2])
        return next((r for r in rows if r["类别"] == kind and np.hypot(float(r["x"]) - x, float(r["y"]) - y) <= 60), None)

    def test_ai_finds_every_pit(self):
        for r in table(self.out / "comparison.csv"):
            if r["方法"] == "新 AI，三种颜色":
                self.assertTrue(all(r[f"坑{k}排名"] for k in (1, 2, 3)), r)

    def check_size(self, row, pit):
        self.assertAlmostEqual(float(row["估算宽度_mm"]), pit[2], delta=0.2 * pit[2])
        self.assertAlmostEqual(float(row["估算深度_mm"]), pit[3], delta=0.2 * pit[3])

    def test_single_photo(self):
        rows = self.rows("steel_a")
        for pit in PITS:
            r = self.near(rows, 0, pit)
            self.assertEqual(r["报警"], "是", pit)
            self.check_size(r, pit)
        self.assertIsNone(self.near(rows, 0, DARK), "太暗的地方不该判断")
        self.assertRegex(self.one, r"占照片里板面的 \d+%")

    def test_two_photos(self):
        rows = self.rows("steel_a", "steel_b")
        for pit in PITS:
            r = self.near(rows, 0, pit)
            self.assertEqual((r["报警"], r["依据"]), ("是", "两张合判"), pit)
            self.check_size(r, pit)
            x, y = at(1, *pit[:2])
            self.assertLess(np.hypot(float(r["第二张x"]) - x, float(r["第二张y"]) - y), 25)
        r = self.near(rows, 0, DARK)
        self.assertEqual((r["报警"], r["依据"], r["第一张分数"]), ("是", "只有第二张看得清", ""))
        r = self.near(rows, 0, GHOST)
        self.assertEqual((r["报警"], r["依据"]), ("只有一张报警", "两张合判"))
        self.assertIn("只有一张报警", self.both)
        r = self.near(rows, 0, SMALL, "小坑")
        self.assertEqual((r["报警"], r["依据"]), ("是", "两张合判"))

    def test_photo_order_does_not_matter(self):
        rows = self.rows("steel_b", "one")  # 第二张当成没登记的新照片，用 --raw2、--outline2、--marks2 给出
        for pit in [*PITS, DARK]:
            self.assertEqual(self.near(rows, 1, pit)["报警"], "是", pit)
        self.assertEqual(self.near(rows, 1, DARK)["依据"], "只有第一张看得清")
        self.assertEqual(self.near(rows, 1, GHOST)["报警"], "只有一张报警")

    def test_each_place_counted_once(self):
        merged = 0
        for photos in (("steel_a",), ("steel_a", "steel_b"), ("steel_b", "one")):
            rows = self.rows(*photos)
            wide = [r for r in rows if r["类别"] == "宽而浅" and r["报警"] == "是"]
            for r in rows:
                if r["类别"] == "小坑" and r["报警"] not in ("", "只有一张报警"):
                    far = [np.hypot(float(w["x"]) - float(r["x"]), float(w["y"]) - float(r["y"])) for w in wide]
                    if min(far) < 58 or min(far) > 62:  # 位置取整以后，正好在 60 像素边上的说不准
                        self.assertEqual(r["报警"].endswith("同一处"), min(far) < 60, (photos, r))
                    merged += r["报警"].endswith("同一处")
        self.assertGreater(merged, 0, "没有碰到两套网格都报警的坑，这项等于没查")

    def test_small_pit_results_are_kept_apart(self):
        for name in ("steel_a", "steel_b"):  # make_figure_fine.py 要读 small_pits_ai_steel_b.csv
            self.assertEqual({r["照片"] for r in table(self.out / f"small_pits_ai_{name}.csv")}, {name})
        made = {p.name for p in (self.folder / "blur").glob("small_pits_ai*")}
        self.assertEqual(made, {"small_pits_ai_steel_b_blur0.csv"}, "--blur 0 不能当成没有填")

    def test_pair_results_are_saved(self):
        alarm = json.loads((self.out / "alarm_pair.json").read_text(encoding="utf-8"))["alarm"]
        self.assertIn(f"报警线 {alarm}", self.fused)
        self.assertEqual({r["几号真坑"] for r in table(self.out / "pair.csv")} - {""}, {"1", "2", "3"})

    def test_missing_pit_does_not_crash(self):
        info = {n: {**i, "pits": [at(k, -200, -200), *i["pits"][1:]]} for k, (n, i) in enumerate(self.info.items())}  # 1 号坑登记到板外
        base = [*self.base[:4], "--out", self.folder / "missing"]
        for said in together(info, ("evaluate", *base), ("fuse", *base)):
            self.assertIn("有 1 个真坑没找到", said)

    def refuse(self, *words):
        """detect.py 应该拒绝这些参数，返回它的说明。"""
        said = io.StringIO()
        with contextlib.redirect_stderr(said), self.assertRaises(SystemExit):
            run(self.info, "detect", *words)
        return said.getvalue()

    def test_wrong_marks_are_refused(self):
        two = self.info["steel_b"]
        words = [*self.base, "--frame", "steel_a", "--raw2", self.folder / "two.raw", "--outline2", text(two["outline"])]
        self.assertIn("--marks2", self.refuse(*words))
        self.assertIn("重合", self.refuse(*words, "--marks2", text(two["corners"][::-1])))
        self.assertIn("距离", self.refuse(*words, "--marks2", text([two["corners"][0], (1900, 1100)])))
        self.assertIn("coordinates", self.refuse(*words, "--marks2", "1300;1100"))

    def test_pair_needs_its_own_alarm_line(self):
        out = self.folder / "empty"
        out.mkdir()
        with contextlib.chdir(out):
            self.assertIn("fuse.py", self.refuse(*[p if p != self.out else out for p in self.base], "--frame", "steel_a", "--frame2", "steel_b"))

    def test_preview_keeps_raw_coordinates(self):
        run(self.info, "detect", "--raw", self.folder / "two.raw", "--preview", "--work", self.folder / "look")
        picture = np.asarray(Image.open(self.folder / "look" / "two.jpg").convert("L")).astype(float)
        self.assertEqual(picture.shape, (HEIGHT, WIDTH))
        x, y = at(1, *LIGHTS[1][1][:2])  # 绿色光斑的中心最亮
        self.assertGreater(picture[int(y), int(x)], 3 * picture[int(y), int(x) - 1000])

    def test_overexposed_place_has_no_size(self):
        planes, clipped = read_raw(self.folder / "two.raw", 12)
        self.assertEqual(size_and_depth(planes, np.ones_like(clipped), at(1, *PITS[0][:2])), (None, None))

    def test_size_does_not_depend_on_where_we_start(self):
        planes, clipped = read_raw(self.folder / "two.raw", 12)
        x, y = at(1, *PITS[1][:2])
        width, depth = size_and_depth(planes, clipped, (x + 9, y - 8))  # 起点偏 1.6 mm，和 2 号真坑出问题时一样
        self.assertAlmostEqual(width, PITS[1][2], delta=0.2 * PITS[1][2])
        self.assertAlmostEqual(depth, PITS[1][3], delta=0.2 * PITS[1][3])


class Small(unittest.TestCase):
    def test_scores_without_every_pit(self):
        found = [(0, 0, 0.9), (0, 0, 0.6), (0, 0, 0.4)]
        self.assertEqual(weakest_and_strongest(found, [2, 1, 3]), (0.4, 0.0))
        self.assertEqual(weakest_and_strongest(found, [1, None, 3]), (0.4, 0.6))
        self.assertEqual(weakest_and_strongest(found, [None] * 3), (0.0, 0.9))
        self.assertEqual(weakest_and_strongest([], [None] * 3), (0.0, 0.0))

    def test_readme_covers_every_script(self):
        commands = re.findall(r"^python (src/\w+\.py)(.*)$", (ROOT / "README.md").read_text(encoding="utf-8"), re.M)
        for script, words in commands:
            self.assertTrue((ROOT / script).exists(), script)
            for option in re.findall(r"--\w+", words):
                self.assertIn(f'"{option}"', (ROOT / script).read_text(encoding="utf-8"), f"{script} 没有 {option}")
        runnable = {f"src/{p.name}" for p in (ROOT / "src").glob("*.py") if "def main(" in p.read_text(encoding="utf-8")}
        self.assertEqual(runnable - {script for script, _ in commands}, set(), "README 的复跑步骤漏了这些脚本")


if __name__ == "__main__":
    unittest.main()
