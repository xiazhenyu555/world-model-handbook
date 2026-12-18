# 代码实验

这里收录正文 **03–05** 配套的三个可运行实验。建议先读对应章节，再来跑实验；每个 lab 的 `README.md` 里写明入口、产出和注意事项。

> 代码来源：Vizuara AI《Build a World Model from Scratch》官方仓库与课程 notebook。中文注释、诊断脚本与实验记录为个人整理；原始出处与版权归原作者所有。官方仓库：<https://github.com/RajatDandekar/build-a-world-model-from-scratch/tree/main>

## 一览

| Lab | 对应正文 | 主要入口 | 运行时做什么 |
|---|---|---|---|
| [03-miniracer](03-miniracer/README.md) | [03 MiniRacer](../03-MiniRacer/README.md) | `mini_world_models_cn.py` 或 `mini_world_models.ipynb` | 收集数据，训练 V → M，再在梦境中训练控制器 C；把结果写到 `output/` |
| [04-minipon](04-minipon/README.md) | [04 MiniPong](../04-MiniPong/README.md) | `pong_worldmodel_zh.ipynb` 或 `pong_worldmodel.py` | 采集 200 局数据，训练 V 与 M，并演示闭环推演 |
| [05-so101-rssm](05-so101-rssm/README.md) | [05 SO-101 与 RSSM](../05-SO101-RSSM/README.md) | `rssm_so101.ipynb` 或 `rssm_so101.py` | 自动下载小样本数据和 checkpoint，运行 RSSM 训练 / 评估 / 可视化 |

## 环境准备

每个 lab 有自己的 `requirements.txt`。建议为实验单独建一个虚拟环境，或直接使用你已经装好 PyTorch 的环境。

```powershell
# 以 03-miniracer 为例；04、05 同理
cd labs\03-miniracer
python -m pip install -r requirements.txt
```

- Python 3.10+。
- `requirements.txt` 列出 `torch`、`numpy`、`matplotlib`。需要运行 notebook 时，另需 JupyterLab / Jupyter Notebook，或在 VS Code、Colab 中打开。
- CPU 可以运行，但训练会慢一些；有 NVIDIA GPU 时 PyTorch 会自动使用 CUDA。05 的 notebook 在免费 Colab GPU 上约十几分钟完成训练，CPU 上可以跳过训练直接加载官方 checkpoint。

## 运行约定

- **03-miniracer**：在 `labs/03-miniracer/` 目录下运行脚本，输出写入同级的 `output/`。进阶的 `mini_world_models_dream_fixed.py` 需要先有主脚本生成的 `output/`，说明见 [该 lab 的 README](03-miniracer/README.md)。
- **04-minipon**：在 `labs/04-minipon/` 目录下运行，输出写到当前目录；建议先看 [代码学习指南](04-minipon/code-guide.md)。
- **05-so101-rssm**：首次运行自动从官方仓库下载 `so101_mini.npz`、`so101_norm.npz`、`rssm_so101.pt` 到当前目录；需要联网。之后可以离线重复运行。

## 不要提交的内容

仓库不提交权重、数据集、中间输出与缓存。`.gitignore` 已忽略 `output/`、`output_fixed/`、`*.pt`、`*.npz`、`*.npy`、`__pycache__/` 等；`03-miniracer/results/metrics.json` 是随专题报告保留的小型实测指标，属于例外。

大文件请通过 release、网盘或运行脚本自行生成，不要直接 `git add` 进来。
