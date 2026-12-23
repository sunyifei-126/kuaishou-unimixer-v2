# UniMixer-V2 · PyTorch

[English](README.md) · [简体中文](README.zh-CN.md) · [arXiv:2612.34300](https://arxiv.org/abs/2612.34300)

一次请求可以带多个候选视频。这个 PyTorch 项目实现了 Mingming Ha 等人的 [UniMixer-V2: Co-Scaling Feature Interaction and Sequence Modeling in Recommenders](https://arxiv.org/abs/2612.34300)，为每个视频预测点击和点赞概率。默认模型在一次请求中只计算一遍用户侧特征。每个候选都能检索用户最近点击的视频，以及此前点击过该视频的用户。

## 项目内有什么

| 命令行参数 | 模型 | 特征和序列如何交互 |
| --- | --- | --- |
| `base` | nUniMixer | 将两段历史分别压缩为一个 token，与三个静态 token 一起混合。 |
| `seq` | nUniMixer-Seq | 每层重新检索原始事件，五个 token 按候选分别交互。 |
| `ui` | UI-nUniMixer-Seq | 用户侧只读取用户信息，候选侧可以读取两侧信息，多个候选共享用户侧计算。 |

三种模型都使用基矩阵组合、沿两个轴的特征混合、可学习的残差步长和逐 token 的归一化 SwiGLU。通过 `--experts 2` 可启用稠密混合专家。项目还提供人工数据生成器、[KuaiRand](https://kuairand.com/) 数据转换、分任务预测头、检查点选择和离线可视化。

## 预测一个请求

在项目根目录使用 Python 3.11 或更高版本。以下命令在 CPU 上生成 2,048 条人工请求，按时间切分数据，训练模型并预测三个视频的分数。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
unimixer generate --out runs/demo --count 2048
unimixer train --epochs 8 --config configs/tiny.json --data runs/demo --checkpoint runs/ui.pt
unimixer evaluate --checkpoint runs/ui.pt --input runs/demo/test.jsonl
unimixer predict --checkpoint runs/ui.pt --input examples/request.jsonl
unimixer inspect --checkpoint runs/ui.pt --input examples/request.jsonl --out runs/request.html
```

用浏览器打开本地 `runs/request.html`，展开候选视频。每层的两列分别对应视频 token 和历史观众 token 的查询，可以查看它们如何在两段历史之间分配注意力。权重只描述检索过程，不能据此推断某次行为对分数的因果影响。

这次运行对[示例请求](examples/request.jsonl)的实际预测如下，概率保留四位小数。

| Video | P(click) | P(like) |
| --- | ---: | ---: |
| v7 | 0.7332 | 0.3690 |
| v24 | 0.2610 | 0.1321 |
| v1 | 0.6871 | 0.3054 |

命令行每行输出一个 JSON 对象，包含 `request` 和 `candidates`。每个候选都保留 `video` 和各任务的 `probabilities`。模型按输入顺序返回分数。下面的代码按点击概率取出排名第一的视频。

```python
from pathlib import Path
from unimixer.data import read
from unimixer.engine import load_checkpoint, predict

model, vocab = load_checkpoint(Path("runs/ui.pt"))
request = read(Path("examples/request.jsonl"))
result = predict(model, vocab, request)[0]
ranked = sorted(result["candidates"], key=lambda item: -item["probabilities"]["click"])
print(ranked[0])
```

## 换成自己的数据

每行 JSON 表示一次请求。`request`、`user`、`tab` 使用字符串，`time` 使用整数。`history` 存储用户之前点击的视频。`candidates` 至少包含一个候选，同一请求中的 `video` 不重复。每个候选的 `audience` 存储之前点击过该视频的用户。两段历史都按时间升序排列，每项为 `[时间, ID]`，时间需严格早于请求，空列表也有效。训练和评估时，每个候选的 `labels` 需提供各任务的整数 0 或 1。预测可以省略标签。

[数据约定](docs/data.md)给出完整的带标签示例。词表只用训练集构建，0 用于补齐，1 表示未知 ID。转换 KuaiRand 前请先查看[数据来源、使用条款和下载方式](https://kuairand.com/)，将解压后的目录放在命令指定的位置。

```bash
unimixer kuairand --csv KuaiRand-1K/data/log_standard_4_22_to_5_08_1k.csv \
  --limit 10000 --history 100 --out runs/kuai
unimixer train --config configs/kuairand.json --data runs/kuai --checkpoint runs/kuai.pt
unimixer evaluate --checkpoint runs/kuai.pt --input runs/kuai/test.jsonl
```

转换器读取文件前 10,000 条曝光，按时间排序，同一时间戳的曝光全部输出后再更新两侧点击历史。每次曝光单独构造一条请求，分别预测点击、关注、点赞、评论、转发和长观看。此处采用小样本时间切分，与论文的完整 UniRank 设置有差异。

## 比较三种模型

```bash
for variant in base seq ui; do
  unimixer train --epochs 8 --config configs/tiny.json --variant "$variant" \
    --data runs/demo --checkpoint "runs/$variant.pt"
  unimixer evaluate --checkpoint "runs/$variant.pt" --input runs/demo/test.jsonl
done
```

这次实验使用 Python 3.12、PyTorch 2.15 和 CPU，随机种子为 17。每批 32 个请求，Adam 学习率为 0.003，模型宽度为 16，共两层。每个模型训练 8 轮，按验证集平均对数损失的最小值选择检查点。下表记录了测试集 1,058 个候选的实测结果，参数量包含嵌入和预测头。

| 模型 | 入选轮次 | 参数量 | 点击 AUC | 点赞 AUC | 对数损失 |
| --- | ---: | ---: | ---: | ---: | ---: |
| nUniMixer | 8 | 26,390 | 0.8596 | 0.7876 | 0.4052 |
| nUniMixer-Seq | 7 | 45,846 | 0.7784 | 0.6989 | 0.4732 |
| UI-nUniMixer-Seq | 7 | 45,846 | 0.8053 | 0.7156 | 0.4629 |

生成器让用户与视频的分组匹配、部分视频的固定热度影响点击概率，再由历史点击构造序列。标签概率没有直接依赖事件次序，因此这组数字无法判断逐层检索在真实流量中的收益。KuaiRand 转换使用人工 CSV 验证。尚未运行完整公开数据集、规模扩展实验或线上实验。

## 代码阅读顺序

1. [数据打包](src/unimixer/data.py)通过 `owner` 把 N 个候选映射到 B 个请求，避免填充候选。
2. 对照[公式和维度](docs/method.md)，查看[特征分组与分支共享](src/unimixer/model.py)和[双轴混合、归一化及逐 token 前馈网络](src/unimixer/layers.py)。
3. [训练和预测入口](src/unimixer/engine.py)包含模型保存与加载。也可以运行 `python examples/score.py runs/ui.pt`。
4. [数学测试](tests/test_math.py)将分解计算与显式拼接矩阵对照，并验证用户共享路径与完整掩码计算的一致性。

```bash
python -m pip install -e '.[dev]'
ruff check src tests examples
python -m pytest -q
python -m build
```

项目代码使用 [MIT 许可证](LICENSE)。论文引用见 [CITATION.cff](CITATION.cff) 和 [KuaiRand 论文](https://doi.org/10.1145/3511808.3557624)。
