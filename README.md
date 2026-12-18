# 世界模型学习手册

从零开始理解并搭建世界模型的中文学习教程：先建立概念地图，再沿着 **MiniRacer → MiniPong → SO-101 / RSSM** 三个小项目，把视觉编码、记忆、预测与规划一步步串起来。

> 当前为第一版，已收录 **01–05**。后续 06–16 的整理计划见 [ROADMAP.md](ROADMAP.md)。

## 课程来源与致谢

本教程的学习主线、部分插图、代码与实验参考的是 **Vizuara AI** 的公开课程 **《Build a World Model from Scratch》**（主讲：Rajat Dandekar）。

- 官方仓库与课程代码：[RajatDandekar/build-a-world-model-from-scratch](https://github.com/RajatDandekar/build-a-world-model-from-scratch/tree/main)
- 官方频道：[Vizuara on YouTube](https://www.youtube.com/@vizuara)
- 中文视频来源：[脑袋要有光（Bilibili）](https://www.bilibili.com/video/BV1Yq4n6QEXM) 的《从零开始构建世界模型》中配视频；各章开头均给出对应视频链接。

本仓库是**个人学习笔记与教程整理**，不是官方教材或官方中文版。课程视频、原始代码、截图与数据的版权归原作者所有；转载或再分发前请先核对上游仓库的许可与署名要求。`labs/05-so101-rssm` 使用的数据来自 [lerobot/svla_so101_pickplace](https://huggingface.co/datasets/lerobot/svla_so101_pickplace)（Apache-2.0）。

## 已收录内容

| 编号 | 章节 | 核心主题 | 配套材料 |
|---|---|---|---|
| 01 | [系列导论](01-系列导论/README.md) | 渲染器 / 模拟器 / 规划器三分类；四个分析维度；五个常见误区 | — |
| 02 | [什么是世界模型](02-什么是世界模型/README.md) | 智能体—环境接口、观测与状态、部分可观测性 | — |
| 02A | [世界模型工具箱](02A-世界模型工具箱/README.md) | 压缩、回报与折扣、价值函数、Actor–Critic | — |
| 03 | [MiniRacer：视觉、记忆与控制器](03-MiniRacer/README.md) | VAE、GRU + MDN、在梦境中训练控制器 | [lab](labs/03-miniracer/README.md) · [MDN 推导](03-MiniRacer/mdn-loss.md) · [梦境漂移排查](03-MiniRacer/dream-drift.md) |
| 04 | [MiniPong：视觉与记忆](04-MiniPong/README.md) | 只构建模拟器；记忆、闭环推演与误差累积 | [lab](labs/04-minipon/README.md) |
| 05 | [SO-101 机器人世界模型与 RSSM](05-SO101-RSSM/README.md) | 确定性状态 vs 随机状态、信念、RSSM、重构损失与 KL | [lab](labs/05-so101-rssm/README.md) |

## 怎么开始

1. 先读 [00-学习路线.md](00-学习路线.md)，了解推荐顺序与各章的自测问题。
2. 按 **01 → 02 → 02A → 03 → 04 → 05** 的顺序阅读。02A 是 03 中控制器和回报概念的前置工具课，建议不要跳过。
3. 读到 03–05 时，配合 `labs/` 中对应的代码实验边读边跑；正文只保留理解所需的推导和片段，完整代码在 `labs/`。
4. 章末的练习题大多已经在正文或 notebook 中，尝试「改一个参数 / 破坏一个模块」来验证理解。

## 目录结构

```text
world-model-handbook/
├─ README.md                       # 本页
├─ 00-学习路线.md                   # 阅读顺序、自测与实验对应
├─ ROADMAP.md                      # 06–16 的整理计划与状态
├─ 01-系列导论/
├─ 02-什么是世界模型/
├─ 02A-世界模型工具箱/
├─ 03-MiniRacer/                   # 正文 + mdn-loss.md + dream-drift.md + figures
├─ 04-MiniPong/
├─ 05-SO101-RSSM/
└─ labs/
   ├─ 03-miniracer/                # MiniRacer：中文脚本、原始 notebook、修复实验
   ├─ 04-minipon/                  # MiniPong：源码、中文 notebook、代码学习指南
   └─ 05-so101-rssm/               # SO-101 / RSSM：脚本与 notebook
```

每个章节以 `README.md` 为唯一正文稿，`figures/` 存放本章实际引用的图片。代码、权重与训练数据不混进正文：代码在 `labs/`，运行时下载或生成的大文件由 `.gitignore` 排除，不提交到仓库。

## 运行代码

- 环境：Python 3.10+、PyTorch、NumPy、Matplotlib（具体版本见各 lab 的 `requirements.txt`）。GPU 可选，训练型实验使用 GPU 会更快。
- 每个 lab 的 `README.md` 写明入口、预计产出和注意事项。Notebook 可在 JupyterLab、VS Code 或 Colab 中打开。
- 仓库**不提交**训练权重、数据集、中间输出；首次运行时脚本会自行生成（05 会自动从官方仓库下载小样本数据与 checkpoint）。
- 生成物通常写入 `output/`、`output_fixed/` 或当前目录，已被 `.gitignore` 忽略。

## 当前进度

第一版：**01–05 已收录**，包括主线正文 6 篇与 3 个代码 lab。06–16 目前只记录在 [ROADMAP.md](ROADMAP.md) 中，暂未创建目录。后续每整理完一讲，就按同样的章节模板加入，不改动已有章节的路径。

## 勘误与交流

发现笔误、断链或代码运行问题，欢迎在仓库提 Issue。引用本手册内容时，请同时注明原始的 Vizuara 课程与官方仓库。
