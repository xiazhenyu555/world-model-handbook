# Lab 05 · SO-101 与 RSSM

对应正文：[05 SO-101 机器人世界模型与 RSSM](../../05-SO101-RSSM/README.md)

本 lab 用 SO-101 机械臂的小样本数据，观察确定性记忆与随机状态各自的问题，然后把它们合成一个 RSSM：给定开头几帧和之后的关节指令，模型要在没有新画面的情况下想象未来；训练由**重构损失**和**KL 损失**共同驱动。

## 文件

| 文件 | 用途 |
|---|---|
| `rssm_so101.ipynb` | 官方引导式 notebook，按「跟踪什么 → 怎样搭 → 怎样训练」组织；首次运行自动下载数据与 checkpoint |
| `rssm_so101.py` | 同一 notebook 的 `# %%` 脚本文本版，可整体运行或用支持 percent cells 的编辑器分节运行 |
| `requirements.txt` | 本 lab 的 Python 依赖 |

> 代码与 notebook 来自 Vizuara AI《Build a World Model from Scratch》官方仓库的 Lecture 4。完整训练/消融/出图用的 `modal_*.py`、PDF 课件和权重未纳入本手册；需要时请查看[官方仓库](https://github.com/RajatDandekar/build-a-world-model-from-scratch/tree/main)。

## 运行

在 `labs/05-so101-rssm/` 目录下：

```powershell
python -m pip install -r requirements.txt
```

推荐直接打开 `rssm_so101.ipynb`（Colab、JupyterLab 或 VS Code）按顺序运行。脚本方式为：

```powershell
python rssm_so101.py
```

首次运行会自动下载三个文件到当前目录（约 40 MB）：

| 文件 | 内容 |
|---|---|
| `so101_mini.npz` | 12 个 episode 的小样本，其中最后 4 个留作评估、从未参与训练 |
| `so101_norm.npz` | 状态与动作的归一化统计量 |
| `rssm_so101.pt` | 官方预训练好的 RSSM checkpoint |

下载地址位于脚本/notebook 开头的 `BASE` 变量：`https://raw.githubusercontent.com/RajatDandekar/build-a-world-model-from-scratch/main/lecture-04-dreams-that-last/data/`。若自动下载失败，可手动把上述三个文件下载到 `labs/05-so101-rssm/`，保持文件名不变。

运行行为：

- **有 GPU**：notebook 会运行约 600 步的 RSSM 训练（免费 Colab GPU 约 15 分钟），然后加载完整 checkpoint 做后续可视化。
- **仅 CPU**：脚本会打印提示并**自动跳过在线训练**，直接用 `rssm_so101.pt` 完成评估与所有图——足够把本讲的直觉学完。
- 运行过程主要生成内嵌图和指标，不会改写 checkpoint；大文件已被 `.gitignore` 排除。

> **数据规模说明**：正文基于课程讲解，提到完整 SO-101 数据为 50 个 fragments、约 11,000 帧；本 lab 为方便本地/Colab 运行，使用的是官方提供的 **12-episode 子集**（其中 4 个 hold-out）。二者不冲突：前者是完整数据规模，后者是教学用小样本。数据集来自 [lerobot/svla_so101_pickplace](https://huggingface.co/datasets/lerobot/svla_so101_pickplace)，许可为 Apache-2.0。

## 读这个实验时要抓住的几件事

1. **观测 ≠ 状态**：画面是 $64\times64\times3$（12,288 个数），真实状态还包含夹爪是否抓稳、方块是否被遮挡等信息；
2. **设计 A（确定性）**：GRU 维护一个确定性记忆，能跟踪部分关节，但长程滚动后会模糊、误差累积；
3. **设计 B（随机）**：每一步从分布采样可以表达多种未来，但若不传递记忆，误差更大；
4. **RSSM**：把 256 维确定性状态 $h$ 与 32 维随机状态 $s$ 拼成 288 维信念状态；训练时用带当前画面的后验和只靠历史/动作的先验之间的 KL 拉近二者；
5. **消融结论**：三套设计使用相同数据、训练步数与匹配参数量比较，60 步后 RSSM 的关节误差显著低于另外两套。图中对比与文中的数值都值得对照着看。

Notebook 末尾有 5 个练习（例如把先验也接上画面、把 `H` 改小、去掉随机路径、画逐维不确定性、把 dream 推到 200 步），适合在读完正文后动手验证。
