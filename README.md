# 多色光车壳凹坑检测

用多色光给钢板拍一张照片，由 AI 自动标出凹坑。这里是截至 2026-12-24 的阶段成果：课题方案、初步验证的代码和结果。

## 目前的结论

AI 还没有赢过现有算法，主要缺真凹坑样本。

下表比较的是：在同一张钢板图上，找全 3 个人工确认的凹坑，要看几个候选。越少越好。

| 方法 | 要看几个候选 |
| --- | --- |
| 现有算法，去掉贴近板边的候选 | 5 |
| AI，多色光 | 10 |
| 现有算法 | 11 |
| AI，只用绿色通道 | 15 |
| AI，多色光，训练时加入仿真的划痕和污迹 | 15 |
| AI，只用绿色通道，训练时加入仿真的划痕和污迹 | 22 |

- AI 只用仿真凹坑训练，表中是 8 次训练取平均的结果。
- 多色光有帮助：两种训练方式下，都比只用绿色少看 5～7 个。
- 仿真的划痕和污迹不够真，加进去反而变差，后面要用实拍的。
- 只有 1 帧图、3 个坑，以上只是线索，不能当作检出率。

![AI 初步验证](results/车壳凹坑_AI初步验证.png)

## 文件

| 位置 | 内容 |
| --- | --- |
| `课题方案.md` | 题目、目标、创新点、实验设计、16 周进度，配图在 `docs/` |
| `src/baseline.py` | 现有算法，按阶段交接代码的思路重写，20 个候选与交接结果一致 |
| `src/train_probe.py` | AI 初步验证：造仿真凹坑、训练、打分 |
| `src/summarize.py` | 汇总多次训练的结果 |
| `src/make_figure.py` | 画上面那张图 |
| `results/` | 候选坐标、逐次结果、汇总和图 |

## 复跑

已在 Python 3.13 上跑通。原始图放到 `data/`，这个文件夹不会被提交。

```bash
python -m pip install -r requirements.txt
```

```bash
python src/baseline.py --raw data/Image_20261210140054962_w4096_h3000_pBayerRG8.raw
```

AI 部分有四种设置：`--mode rgb` 或 `--mode g`，各自再加或不加 `--marks`。每种设置训练 8 次，约 1～2 分钟。

```bash
python src/train_probe.py --raw data/Image_20261210140054962_w4096_h3000_pBayerRG8.raw --mode rgb
```

四种设置都跑完后汇总、出图：

```bash
python src/summarize.py --raw data/Image_20261210140054962_w4096_h3000_pBayerRG8.raw
```

```bash
python src/make_figure.py --raw data/Image_20261210140054962_w4096_h3000_pBayerRG8.raw
```

换一张图时，要先在 `src/common.py` 里重新标钢板轮廓和真坑坐标。

## 没有放进来的内容

原始图像和内部资料没有上传。
