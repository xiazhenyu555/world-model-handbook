# Lab 04 · MiniPong：你的第一个世界模型

对应正文：[04 MiniPong：视觉与记忆](../../04-MiniPong/README.md)  
配套导读：[《pong_worldmodel.py》初学者学习指南](code-guide.md)

这一讲**只构建世界模型的模拟器**：没有控制器、规划器、奖励或强化学习。一个 32×32 的乒乓球小游戏，200 局随机游玩、每局 120 步，共 24,000 个「帧 + 动作」样本；模型要学会在引擎关闭后，只靠按键自己画出下一帧。

## 文件

| 文件 | 用途 |
|---|---|
| `pong_worldmodel_zh.ipynb` | **推荐入口**。带中文讲解的交互式 notebook，按 cell 逐步运行 |
| `pong_worldmodel.py` | 与 notebook 对应的纯 Python 脚本，用 `# %%` 分节，可整体运行 |
| `pong_env.py` | MiniPong 环境（游戏规则与渲染），被主脚本导入 |
| `code-guide.md` | 逐段对照源码的初学者学习指南，含张量形状、公式小抄、常见问题、练习题 |
| `requirements.txt` | 本 lab 的 Python 依赖 |

> 英文原版 notebook 与 README 没有放入本手册正文；代码源自 Vizuara AI 官方仓库，中文 notebook 与学习指南用于辅助阅读。

## 运行

在 `labs/04-minipon/` 目录下：

```powershell
python -m pip install -r requirements.txt
python pong_worldmodel.py
```

- 也可以用 JupyterLab、VS Code 或 Colab 打开 `pong_worldmodel_zh.ipynb` 按 cell 运行。Notebook 中已内联环境定义；脚本方式则通过 `pong_env.py` 导入环境，所以两种方式都需要保持当前目录为 `labs/04-minipon/`。
- 参考耗时：官方 README 给出的数据是笔记本电脑 CPU 约 8–10 分钟（具体因机器和依赖版本而异）。
- 运行时会在当前目录生成 `pong_wm.pt` 与 `plot_env_frames.png`、`plot_v_recon.png`、`plot_memory_snap.png`、`plot_pred_next.png`、`plot_dream_play.png` 等结果图。这些文件已被 `.gitignore` 忽略，不会提交。

## 读这个实验时要抓住的几件事

1. **压缩**：V 把 32×32×3（3,072 个数）的帧压成 12 维编码 `z`，再解码回画面。
2. **记忆**：单帧只有球的位置，没有速度；M 用 128 维记忆 `h` 汇总历史，预测下一帧的编码（预测变化量，而不是直接回归编码）。
3. **注意力损失权重**：球只有少数亮像素，普通像素重构损失会忽略它——需要提高亮像素权重。
4. **闭环**：部署时把模型自己的预测编码喂回下一步，不再有真实帧纠偏；开始几步还能跟上，随后逐渐漂移。这正是 05 引入 RSSM 要解决的问题。

## 推荐读法

先看 [code-guide.md](code-guide.md) 的第 0–2 节建立全局地图，再回到 notebook 或 `pong_worldmodel.py` 按节读。指南最后有「五个练习：动手破坏模型」，例如把 `Z` 改成 3、删掉记忆、去掉小球加权、去掉平滑项、延长梦境——每一个都会以不同方式弄坏模型，适合用来检验是否真的理解了各组件。

另外提醒：`pong_worldmodel.py` 的顶部注释里提到的 `pong_worldmodel.ipynb` 是官方英文 notebook，本手册没有复制它；中文入口使用 `pong_worldmodel_zh.ipynb` 即可。
