# Lab 03 · MiniRacer：V → M → C

对应正文：[03 MiniRacer：视觉、记忆与控制器](../../03-MiniRacer/README.md)  
配套专题：[MDN 负对数似然与 logsumexp](../../03-MiniRacer/mdn-loss.md) · [梦境漂移排查与修复](../../03-MiniRacer/dream-drift.md)

本实验在 MiniRacer 小游戏上把 Ha & Schmidhuber (2018) 的 World Models 思路缩小实现一遍：**视觉 V → 记忆与预测 M → 在梦境中训练的控制器 C**。代码与思路来自 Vizuara AI 课程的对应讲次；`mini_world_models_cn.py` 是原始 notebook 的中文注释、线性脚本版。

## 文件

| 文件 | 用途 |
|---|---|
| `mini_world_models_cn.py` | **主入口**。中文注释的完整线性脚本：环境、数据、V、M、C、验收依次跑完 |
| `mini_world_models.ipynb` | 原始英文 notebook，按讲解顺序组织 |
| `mini_world_models_dream_fixed.py` | 进阶实验：固定视觉编码、使用预测均值、多步微调，比较修复前后的梦境漂移 |
| `results/metrics.json` | 上述修复实验的实测指标（150 局新赛局），对应 [dream-drift.md](../../03-MiniRacer/dream-drift.md) |
| `requirements.txt` | 本 lab 的 Python 依赖 |

## 运行主实验

在 `labs/03-miniracer/` 目录下：

```powershell
python -m pip install -r requirements.txt
python mini_world_models_cn.py
```

也可以打开 `mini_world_models.ipynb`，按 cell 顺序运行（JupyterLab、VS Code 或 Colab 均可）。

脚本会把所有产物写到同级的 `output/`：

- `dataset.npz`：采集到的帧、动作、奖励与赛道；
- `vae.pt`、`mdn.pt`：训练好的视觉与记忆/预测权重；
- `controller_theta.npy`、`results.json`：控制器参数与结果汇总；
- `plot_*.png`：数据样本、重建、记忆探针、梦境、控制器验收等图。

> **数字说明**：正文笔记沿用了视频中的口语说法「约 120 个回合」，而本仓库脚本实际配置为 `EPISODES, T = 150, 150`（见脚本顶部），`dream-drift.md` 的实测也基于 150 局数据。以代码中的实际配置为准。脚本固定 `SEED=0`；不同硬件、依赖版本下耗时与末位数值可能略有差异。代码注释给出的参考是 CPU 也能在十几分钟内完成，有 GPU 会更快，具体耗时因机器而异。

## 进阶实验：梦境为什么会漂移

先确保上面已经生成了 `output/`，然后运行：

```powershell
python -B -X utf8 .\mini_world_models_dream_fixed.py --train
```

它从原始 `output/mdn.pt` 出发，微调一个修复版 M，把结果写入 `output_fixed/`（新增 `mdn_multistep.pt`、对照图 `plot_m_dream.png`、漂移曲线 `plot_m_drift.png`、完整指标 `metrics.json`）。如果此前已经生成过 `output_fixed/mdn_multistep.pt`，可以不加 `--train`，只重新生成图与指标。

实验的问题、对照设计与结果解读见 [03-MiniRacer/dream-drift.md](../../03-MiniRacer/dream-drift.md)。仓库中保存的 [results/metrics.json](results/metrics.json) 是这次实测的结果副本，方便不重训先读结论。

## 读到代码时抓住这几件事

- **V**：把 24×24×3 的画面压成 16 维编码 `z`，属于 VAE 式自编码器；
- **M**：GRU 维护 160 维隐藏状态（记忆），MDN 输出 5 个高斯分量来保留多峰未来，另有奖励预测头；
- **C**：只有 51 个参数左右的线性策略，用进化策略在 M 的「梦境回滚」里优化，训练时不访问真实环境；
- **误差累积**：自回归地把自己的预测当作下一步输入，是 04 和 05 继续解决的动机。

代码里的练习题（文件末尾注释）会引导你改温度、改 `Z`、改 `K`、延长梦境，观察每种破坏分别破坏了什么。开始前可先扫一眼 [MDN 推导](../../03-MiniRacer/mdn-loss.md)，会更容易读懂 `mdn_loss`。
