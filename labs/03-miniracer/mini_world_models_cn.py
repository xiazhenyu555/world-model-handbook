# -*- coding: utf-8 -*-
"""
Mini World Models —— 在赛道上把 V · M · C 从零搭一遍（普通 Python 脚本版，带中文注释）

对应课程：Build a World Model from Scratch（Vizuara AI）第 3 讲。
原始 notebook：mini_world_models.ipynb（本文件是它的线性版本，逻辑完全一致）。

整体流程（踩在 Ha & Schmidhuber 2018《World Models》的思路上）：

    第 1 节  世界本身  : MiniRacer 迷你赛车游戏 + 随机策略采数据
    第 2 节  V（视觉） : 卷积变分自编码器 VAE，把 24x24x3 的画面压成 16 个数的编码 z
    第 3 节  M（记忆） : GRU + 混合密度网络(MDN) + 奖励头，预测"下一帧的 z"和"这一步的奖励"
    第 4 节  C（控制器）: 只有 51 个参数的线性策略，用进化策略(ES)在 M 的"梦境"里训练
    第 5 节  验收       : 把在梦里练出来的司机放回真实赛道，看技能能不能迁移过来

核心思想一句话：先学会"看懂世界"（V），再学会"想象世界"（M），
最后在"想象出来的世界"里练车（C）——训练全程不碰真实游戏引擎。
"""

import math
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib import rcParams

# =============================================================================
# 0 · 环境准备：随机种子、设备、绘图风格
# =============================================================================

# 固定随机种子，保证每次运行结果一致（便于和课程里的数字对照）
SEED = 0
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# 有 GPU 就用 GPU，否则 CPU。这个 notebook 在 CPU 上也只需要十几分钟
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

# ---- 绘图风格（Vizuara 的"暖纸感"配色） --------------------------------------
# 注意：图里的文字仍用英文，避免 matplotlib 中文字体缺失导致方块乱码；
#      代码注释用中文解释每一处含义。
PAPER, INK, MUTED = "#FBF9F1", "#16130D", "#6D665A"
TEAL, GOLD, CLAY = "#2E8F8F", "#DD9F3E", "#C96442"
rcParams.update({
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.family": "serif", "axes.titlesize": 13, "axes.titleweight": "bold",
})

# 是否在保存图片的同时弹窗显示。
# 注意：弹窗会阻塞脚本（每张图都要手动关闭），所以在无界面/批量运行时建议保持 False。
# 图片无论如何都会写入 output/ 目录，不会丢。
SHOW_PLOTS = False

# ---- 输出目录 ---------------------------------------------------------------
# 所有产物（图片、模型权重、结果汇总）统一写到脚本同级的 output/ 目录里，
# 不再散落在当前工作目录中。目录不存在会自动创建。
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def out_path(filename):
    """把文件名拼到 output 目录下，返回完整路径（避免各处重复拼接）。"""
    return os.path.join(OUTPUT_DIR, filename)


# 全局超参（和 notebook 保持一致）
Z = 16            # 视觉编码维度：每帧压缩成 16 个数字
K = 5             # MDN 混合分量个数：每次预测给出 5 个"候选未来"
H = 160           # GRU 隐藏状态维度（相当于"记忆卡片"的格子数）
EPISODES, T = 150, 150   # 数据集规模：150 局 × 每局 150 步


# =============================================================================
# 1 · 世界：MiniRacer
# =============================================================================

class MiniRacer:
    """
    迷你赛车环境（一个环形跑道 + 一辆只能左右打方向的车）。

    环境接口遵循强化学习的标准三件套：
        reset()        -> 重置世界，返回第一帧观测（24x24x3 的 RGB 图像）
        step(action)   -> 前进一步，返回 (新观测, 奖励, 是否结束)
        state          -> 真实隐藏状态（theta, d, phi, direction），玩家看不到

    关键设计（读两遍）：
        每次 reset() 时，用一次"隐藏的抛硬币"决定这一局车是【顺时针】还是【逆时针】跑。
        这个方向是世界的真实状态，但【任何单帧画面都看不出来】——一帧只告诉你车在哪，
        不告诉你车往哪个方向开。这正是"观测 ≠ 状态"的经典缺口，
        后面它逼迫 M 必须携带记忆，并且必须预测"多个分支的未来"而不是单一猜测。
    """

    SIZE = 24                                   # 图像边长 24 像素
    ACTIONS = 3                                 # 动作数：0=左打，1=直行，2=右打
    R, HALF_W, SPEED = 8.0, 2.2, 1.5            # 环形跑道半径 / 半宽 / 车速
    # 各种物体的颜色（0~1 浮点 RGB）
    GRASS = np.array([0.16, 0.34, 0.16], np.float32)   # 草地
    ROAD = np.array([0.44, 0.44, 0.46], np.float32)    # 路面
    KERB = np.array([0.75, 0.72, 0.62], np.float32)    # 路缘石
    CAR = np.array([0.92, 0.20, 0.15], np.float32)     # 红车

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        c = (self.SIZE - 1) / 2                 # 图像中心坐标
        # 生成每像素到中心的距离场，用半径区间判断哪些是路面、哪些是路缘
        yy, xx = np.mgrid[0:self.SIZE, 0:self.SIZE]
        rad = np.sqrt((xx - c) ** 2 + (yy - c) ** 2)
        self.track = np.tile(self.GRASS, (self.SIZE, self.SIZE, 1)).astype(np.float32) #  作为 observe() 的画布
        self.track[np.abs(rad - self.R) <= self.HALF_W] = self.ROAD            # 环形路面
        self.track[np.abs(np.abs(rad - self.R) - self.HALF_W) <= 0.45] = self.KERB  # 内外路缘
        self._c = c
        self.reset()

    def reset(self):
        """开始新的一局：随机起点角度、横向偏移、车头偏角，以及隐藏的行驶方向。"""
        self.theta = self.rng.uniform(0, 2 * np.pi)   # 车在环形上的角度位置
        self.d = self.rng.uniform(-1.0, 1.0)          # 相对中心线的横向偏移
        self.phi = self.rng.uniform(-0.2, 0.2)        # 车头相对切线的偏角
        self.direction = int(self.rng.choice([-1, 1]))  # 【隐藏的抛硬币】：+1 逆时针 / -1 顺时针
        self.t = 0                                    # 当前步数
        return self.observe()

    @property
    def state(self):
        """真实状态（含隐藏方向）。agent 永远看不到这一项。"""
        return np.array([self.theta, self.d, self.phi, self.direction], np.float32)

    def observe(self):
        """把当前状态渲染成一帧 24x24x3 的图像（画布上贴一个 2x2 的红车）。"""
        img = self.track.copy()
        r = self.R + self.d
        x = self._c + r * np.cos(self.theta)
        y = self._c + r * np.sin(self.theta)
        xi, yi = int(round(x)), int(round(y))
        # 用 2x2 的小方块表示车，让它不至于小到被卷积层忽略
        for dx in (0, 1):
            for dy in (0, 1):
                px, py = xi + dx - 1, yi + dy - 1
                if 0 <= px < self.SIZE and 0 <= py < self.SIZE:
                    img[py, px] = self.CAR
        return img

    def step(self, action):
        """
        前进一步。
        动作只影响车头偏角 phi；phi 影响横向偏移 d；d 决定奖励（越靠中间分越高）。
        注意 theta 的更新用到了 self.direction —— 所以"往哪边走"确实取决于那个隐藏硬币。
        """
        # 转向：动作 -1/0/+1（相对"直行"），把 phi 限制在 [-0.7, 0.7]
        self.phi = float(np.clip(self.phi + 0.16 * (action - 1), -0.7, 0.7))
        # 横向偏移：由偏角累积
        self.d = float(self.d + 1.1 * np.sin(self.phi))
        if abs(self.d) > self.HALF_W:                 # 蹭到路缘：被夹回来，并损失一部分偏角
            self.d = float(np.clip(self.d, -self.HALF_W, self.HALF_W))
            self.phi *= 0.4
        # 沿环形前进：角速度 = 方向 × 车速 / 当前半径
        self.theta = (self.theta + self.direction * self.SPEED / (self.R + self.d)) % (2 * np.pi)
        # 奖励：1 表示压中心线完美，0 表示贴着路缘
        reward = 1.0 - abs(self.d) / self.HALF_W
        self.t += 1
        return self.observe(), float(reward), self.t >= 150   # 每局固定 150 步


# -----------------------------------------------------------------------------
# 1.1 · 用随机策略采集数据集
# -----------------------------------------------------------------------------
# 世界模型是从"经验"里学出来的，所以先要有经验。
# 让一个完全随机的司机跑 150 局 × 150 步 = 22,500 帧，
# 每步记录三样东西：画面、动作、奖励，并且【按时间顺序】保存（M 要学"这一步怎么接下一步"）。
#
# 为什么用随机司机？因为这就是整个系统能拿到的全部真实经验——
# V、M、C 全都只从这一堆"瞎开"的数据里学出来，这正是结果让人意外的地方。
# -----------------------------------------------------------------------------

def collect_dataset(env, seed=SEED):
    rng = np.random.default_rng(seed)                      # ① 独立的随机数发生器
    frames  = np.zeros((EPISODES, T, 24, 24, 3), np.float32)  # ② 预分配三大数组
    actions = np.zeros((EPISODES, T), np.int64)
    rewards = np.zeros((EPISODES, T), np.float32)
    for e in range(EPISODES):                              # ③ 逐局
        obs = env.reset()                                  #    重置世界，拿第一帧
        for t in range(T):                                 # ④ 逐步
            a = int(rng.integers(0, 3))                    #    随机选动作 0/1/2
            frames[e, t], actions[e, t] = obs, a           #    先记「看到的」和「做了什么」
            obs, r, done = env.step(a)                     #    推进世界
            rewards[e, t] = r                              #    再记「得到的分数」
    return frames, actions, rewards

def show_dataset_samples(frames):
    """把数据集中取出的 8 帧画面拼成一张图，直观确认"世界长什么样"。"""
    fig, axes = plt.subplots(1, 8, figsize=(12, 1.9))
    for i in range(8):
        axes[i].imshow(frames[i, i * 9])
        axes[i].axis("off")
    fig.suptitle("MiniRacer — eight raw observations from the dataset", y=1.12)
    plt.tight_layout()
    plt.savefig(out_path("plot_env_frames.png"), dpi=150, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)


# =============================================================================
# 2 · V —— 视觉模型：卷积变分自编码器（ConvVAE）
# =============================================================================
# 任务：把每帧 24x24x3 = 1728 个数，压缩成只有 16 个数的编码 z，并且能从 z 把画面画回来。
#
# 为什么 16 个数够？因为这个世界里唯一会变的东西就是"车在哪"，赛道是背景墙。
#
# 自编码器：一个 encoder（帧 → z）+ 一个 decoder（z → 帧），一起训练，
#           训练信号就是"重建误差"——画回来的帧和原图差多少。
#
# 变分自编码器(VAE)：普通 AE 把每帧映射成编码空间里的一个【点】，
#           点与点之间可能解码成乱码。VAE 改成映射成一个【小区间】：中心 mu + 方差 sigma，
#           训练时从区间里【采样】一个点去解码 z = mu + sigma*noise。
#           解码器必须应付区间里每个位置，于是编码空间变得平滑、有意义。
#
#   · 重参数化技巧(reparameterisation)：无法对"随机采样"求导，
#     所以把随机性抽出来变成外部 noise：z = mu + sigma*noise，梯度就能穿过 mu、sigma。
#   · KL 项：把每个区间往标准正态 N(0,1) 拉，防止 encoder 偷偷把 sigma 压到 0、退化成普通 AE。
#
# 为什么非要卷积？车只占 576 个像素里的 4 个（0.7%），
# 全连接层会把这个小信号淹没在恒定背景里，结果就是 loss 平掉、重建出"空赛道没有车"。
# 卷积层的权重在整幅图上共享，"红色斑块探测器"在哪个角落都管用。
#
# 两个工程细节：
#   · 对"会动的像素"加权：和空赛道不同的像素权重 ~30 倍——重建"变化的部分"，而不是"墙纸"。
#   · 训练时给 z 额外加点噪声 (+0.10*noise)：让解码器在编码附近的邻域也训练过，
#     因为之后 M 预测出来的 z 一定是"接近但不完全等于"真实编码。
# =============================================================================

class ConvVAE(nn.Module):
    """卷积 VAE：输入 (B,24,24,3)，输出重建帧 + mu + logvar。"""

    def __init__(self):
        super().__init__()
        # 编码器：3x24x24 -> 16x12x12 -> 32x6x6 -> flatten 1152
        self.enc = nn.Sequential(
            nn.Conv2d(3, 16, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 4, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(),
        )
        # 两个线性头：分别给出编码的均值 mu 和对数方差 logvar
        self.mu = nn.Linear(1152, Z)
        self.logvar = nn.Linear(1152, Z)
        # 解码器入口：把 z 升维回 1152，再 reshape 成 32x6x6 的特征图
        self.fc = nn.Linear(Z, 1152)
        # 解码器：转置卷积逐步放大回 24x24x3，Sigmoid 把输出压到 [0,1]（图像取值范围）
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(16, 3, 4, stride=2, padding=1), nn.Sigmoid(),
        )

    def encode(self, x):
        """图像 -> (mu, logvar)。x 是 (B,H,W,C)，需要先转成 PyTorch 的 (B,C,H,W)。"""
        h = self.enc(x.permute(0, 3, 1, 2))
        return self.mu(h), self.logvar(h)

    def decode(self, z):
        """编码 -> 图像，输出形状 (B,H,W,C)。"""
        return self.dec(self.fc(z).view(-1, 32, 6, 6)).permute(0, 2, 3, 1)

    def forward(self, x):
        """完整前向：编码 -> 重参数化采样 -> 解码。"""
        mu, logvar = self.encode(x)
        # 重参数化：z = mu + std * noise，noise ~ N(0,1)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z), mu, logvar


def train_vae(frames_flat, empty_track):
    """
    训练 VAE。
    frames_flat : (N,24,24,3) 所有帧展平成一个大张量
    empty_track : (24,24,3) 空赛道，用来算"哪些像素在动"的权重
    """
    vae = ConvVAE().to(device)
    opt = torch.optim.Adam(vae.parameters(), lr=2e-3)

    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(frames_flat), batch_size=256, shuffle=True
    )

    t0 = time.time()
    for epoch in range(30):
        total = 0.0
        for (x,) in loader:
            x = x.to(device)

            # 编码 -> 重参数化采样
            mu, logvar = vae.encode(x)
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
            # 额外噪声：让解码器也在编码附近的一小圈邻域上练过（M 的预测会落在"附近"）
            z = z + 0.10 * torch.randn_like(z)

            xhat = vae.decode(z)

            # 像素权重：与空赛道差异越大，权重越高（车/变化处 ~31 倍，背景 = 1 倍） 逐像素相减，只有车那 4 个像素非零，于是它们的重建权重被放大到 ~31 倍
            w = 1.0 + 30.0 * (x - empty_track).abs().mean(-1, keepdim=True)

            # 重建损失：加权二值交叉熵（图像在 [0,1]，用 BCE 很自然）
            recon = (w * F.binary_cross_entropy(xhat, x, reduction="none")).sum() / len(x)
            # KL 散度：把 (mu, sigma) 拉向标准正态 KL 散度化简后的loss
            kl = -0.5 * torch.mean(torch.sum(1 + logvar - mu ** 2 - logvar.exp(), dim=1))

            loss = recon + 1.0 * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(x)

        if (epoch + 1) % 3 == 0:
            print(f"epoch {epoch + 1:2d}  loss {total / len(frames_flat):8.2f}")

    print(f"V trained in {time.time() - t0:.0f}s   "
          f"({sum(p.numel() for p in vae.parameters()):,} parameters)")
    # 说明：前几个 epoch 的 loss 会卡在一个"平台期"（V 只学会了画空赛道、没画车），
    #      等卷积核锁定住红色斑块之后才会突然往下掉。别因为一开始不动就慌。
    return vae


def show_vae_report(vae, frames_flat, frames):
    """V 的成绩单：① 重建效果 ② 编码空间是否平滑（两个编码之间插值）。"""
    vae.eval()
    with torch.no_grad():
        # ---------- 测试 1：能不能只用 16 个数把画面画回来 ----------
        test = frames_flat[:20000:2611][:8].to(device)   # 从数据里均匀抽 8 帧
        recon, _, _ = vae(test)

        fig, axes = plt.subplots(2, 8, figsize=(12, 3.4))
        for i in range(8):
            axes[0, i].imshow(test[i].cpu())
            axes[0, i].axis("off")
            axes[1, i].imshow(recon[i].cpu().clamp(0, 1))
            axes[1, i].axis("off")
        axes[0, 0].set_title("original", loc="left", color=TEAL)
        axes[1, 0].set_title("V's reconstruction (from 16 numbers)", loc="left", color=CLAY)
        fig.suptitle("V - 1,728 pixels -> 16 numbers -> 1,728 pixels", y=1.02)
        plt.tight_layout()
        plt.savefig(out_path("plot_v_recon.png"), dpi=150, bbox_inches="tight")
        if SHOW_PLOTS:
            plt.show()
        plt.close(fig)

        # ---------- 测试 2：同一局里相隔 26 步的两帧，在编码之间插值 ----------
        # 这 9 个编码里，只有首尾两个是真实存在的；中间 7 个是"编造"的。
        # 如果 VAE 训练得好，它们也应该解码成合理的画面，车沿着环平滑移动。
        e_walk = 2
        z1, _ = vae.encode(torch.tensor(frames[e_walk, 0:1]).to(device))
        z2, _ = vae.encode(torch.tensor(frames[e_walk, 26:27]).to(device))
        steps = torch.linspace(0, 1, 9, device=device).view(-1, 1)   # 0, 0.125, ..., 1
        walk = vae.decode(z1 + steps * (z2 - z1))

        fig, axes = plt.subplots(1, 9, figsize=(12, 1.8))
        for i in range(9):
            axes[i].imshow(walk[i].cpu().clamp(0, 1))
            axes[i].axis("off")
        axes[0].set_title("code A", loc="left", color=TEAL)
        axes[-1].set_title("code B", loc="right", color=GOLD)
        fig.suptitle("The smooth walk - the car glides around the track between two codes", y=1.15)
        plt.tight_layout()
        plt.savefig(out_path("plot_v_walk.png"), dpi=150, bbox_inches="tight")
        if SHOW_PLOTS:
            plt.show()
        plt.close(fig)


# =============================================================================
# 3 · M —— 记忆模型：GRU + 混合密度头(MDN) + 奖励头
# =============================================================================
# 任务：给定当前编码 z、采取的动作 a、以及到目前为止看到的一切（记忆 h），
#       预测【下一个编码】。这是整篇论文的心脏——那个"负责想象"的网络。
#
# · 循环记忆 (GRU)：单帧无法告诉你行驶方向，所以只看当前帧的网络不可能预测下一帧。
#   M 携带一个隐藏状态 h（160 个数），像一张每一步都会被重写的"索引卡"，
#   把三个东西糅在一起：旧卡片、新编码 z、动作 a。
#   GRU 的更新门 u：h_new = (1-u)*h_old + u*h_tilde。
#   门关(u≈0) -> 原样复制，这条"纯复制路径"就是长期记忆的全部秘密；
#   门开(u≈1) -> 用新证据覆盖。（论文用的是 LSTM，保护机制一样，只是多一个门。）
#
# · 混合密度网络 (MDN)：隐藏方向的问题在这里咬人。在一局刚开始时，
#   真实的下一位置确实是"两边都有"（顺时针/逆时针在数据里都真的出现过）。
#   只输出一个猜测的网络会学成两者的【平均】——一辆几乎不动的车，一个从未发生过的未来。
#   MDN 的解法：输出 K=5 个【候选未来】+ 各自概率：
#       pi       : 5 个分支概率（选哪个未来？）
#       mu_k     : 分支 k 的中心（完整的 16 维编码）
#       sigma_k  : 分支 k 有多模糊
#   预测时：先按 pi 抽一个分支 k，再在分支内采样 z = mu_k + sigma_k * noise。
#   训练时：计算"整个菜单"给真实下一个编码分配的概率，然后把它推高
#           （就是 mdn_loss 里的 logsumexp：各分支概率之和的对数）。
#   把真实岔路的两个分支都保活的菜单得分高；把两边平均掉的菜单得分极差——
#   所以"诚实地表达不确定性"就是 loss 直接掏钱买的东西。
#
# · 奖励头 rhat(h)：一个很小的头，输出"这一步能得多少分"。
#   因为第 4 节 C 要在 M 的梦里训练，而梦里没有游戏引擎来发分数。
#   要让梦成为游戏的完整替代品，M 必须连奖励也一起学会。
#
# 还有个忠于论文的细节：训练 M 用的是从 V 的"区间"里【采样】出来的编码（mu + sigma*noise），
# 而不是干净的中心 —— 这样 M 才能对它以后自己产生的"接近但不精确"的编码保持鲁棒。
# =============================================================================

class MDNRNN(nn.Module):
    """GRU + MDN 头 + 奖励头。一次前向把一个序列的每个时间步的预测都算出来。"""

    def __init__(self):
        super().__init__()
        # 输入是 [z(16) 和 动作onehot(3)] 拼接 = 19 维；隐藏状态 160 维
        self.rnn = nn.GRU(Z + 3, H, batch_first=True)
        self.pi = nn.Linear(H, K)                   # 5 个分支的概率 logits
        self.mu = nn.Linear(H, K * Z)               # 5 × 16 个分支中心
        self.logsig = nn.Linear(H, K * Z)           # 5 × 16 个分支对数标准差
        self.rhead = nn.Linear(H, 1)                # 这一步的奖励预测
    # 训练：一次喂整条序列，GRU 内部自动串历史 
    # 所以 out[t] 天然就携带了 t 及之前的全部历史。返回的 h 只是「第 149 步那一刻的记忆快照」，对训练没用了
    def forward(self, z, a_onehot, h=None):
        # out 是「每一帧的理解」，长度 T 个（第 0 步的想法、第 1 步的想法……）
        # h 是「走到现在为止的全部记忆」，只有 1 个（被压缩成 160 个数） h 的形状第一维是 1，那是层数（单层 GRU），不是序列。所以 h 里没有时间维度 —— 它是「此刻」这一个状态。
        out, h = self.rnn(torch.cat([z, a_onehot], -1), h)
        # T 150 步减去最后一步，因为没有「再下一步」做标签
        B, T_, _ = out.shape # B = 16 局 T 每条序列有几步 149 _隐藏维度 H，用不上所以丢弃	160
        return ( 
            self.pi(out),                                        # (B,T,K) (B, T, 160) → (B, T, 5)
            self.mu(out).view(B, T_, K, Z),                      # (B,T,K,Z) (B,T,80) → (B,T,5,16)
            self.logsig(out).view(B, T_, K, Z).clamp(-5, 2),     # 夹一下，防止 sigma 爆炸/归零 结构同 mu，但语义是对数标准差  预测的logsig 相当于是对sig取log  然后使用exp还原，保证sig > 0
            self.rhead(out).squeeze(-1),                         # (B,T) (B,T,1) → (B,T) .squeeze(-1) 去掉这个长度 1 的维度
            h,                                                   # 新的隐藏状态 回传给自己，下一步接着用
        )

# MDN-RNN 作为随机世界模型（Stochastic World Model）的核心原理：学习的不是一条确定的状态转移路径，而是状态转移的条件概率分布。
def mdn_loss(pi, mu, logsig, target):
    """
    MDN 的负对数似然损失。
    对每个时间步：算出真实下一个编码 target 在"每个高斯分支"下的对数似然，
    再按分支概率 log_softmax(pi) 加权求和（logsumexp），取负号最小化。
    """
    t = target.unsqueeze(2)                                  # (B,T,1,Z) 便于和 mu (B,T,K,Z) 广播
    # 每个分支的对数高斯密度（含常数项）
    logp = -0.5 * (((t - mu) / logsig.exp()) ** 2 + 2 * logsig + math.log(2 * math.pi))# 这行就是多元高斯的对数密度公式
    logp = logp.sum(-1) + F.log_softmax(pi, -1)              # 在 Z 维求和，加上分支权重
    return -torch.logsumexp(logp, -1).mean()                 # 整个菜单的总似然


def encode_dataset(vae, frames_flat):
    """用训练好的 V 把所有帧编码成 z（注意是【采样】的 z，不是 mu）。"""
    zs_parts = []
    with torch.no_grad():
        for i in range(0, len(frames_flat), 4096):
            m, lv = vae.encode(frames_flat[i:i + 4096].to(device))
            zs_parts.append((m + torch.randn_like(m) * (0.5 * lv).exp()).cpu())
    return torch.cat(zs_parts).view(EPISODES, T, Z)

# 训练世界模型时，既学习下一帧编码的概率分布，也学习对应的奖励。
def train_mdn(zs, a1h, rew):
    """训练 M：预测下一帧编码（MDN 损失）+ 预测本步奖励（MSE 损失）。"""
    mdn = MDNRNN().to(device)
    opt = torch.optim.Adam(mdn.parameters(), lr=1e-3)
    t0 = time.time()

    for epoch in range(30):
        perm = torch.randperm(EPISODES)
        total = 0.0
        for i in range(0, EPISODES, 16):
            idx = perm[i:i + 16] #一次喂 16 局
            z = zs[idx].to(device)
            a = a1h[idx].to(device)
            r = rew[idx].to(device)

            # 输入 t=0..T-2，目标是 t=1..T-1（预测"下一步"）
            pi, mu, logsig, rhat, _ = mdn(z[:, :-1], a[:, :-1]) # 输入 t=0..148 
            # 目标 t=1..149  奖励目标 t=0..148
            loss = mdn_loss(pi, mu, logsig, z[:, 1:]) + 10.0 * F.mse_loss(rhat, r[:, :-1])

            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)

        if (epoch + 1) % 3 == 0:
            print(f"epoch {epoch + 1:2d}  loss {total / EPISODES:8.3f}")

    print(f"M trained in {time.time() - t0:.0f}s   "
          f"({sum(p.numel() for p in mdn.parameters()):,} parameters)")
    return mdn


def sample_mdn(pi, mu, logsig, temperature=1.0):
    """
    从 MDN 的"菜单"里采样一个编码。
    ① 按温度缩放后的概率挑一个分支 k；
    ② 在该分支的高斯里采样  z = mu_k + sigma_k * noise。
    temperature < 1 比数据更"稳"，> 1 更"野"。
    """
    probs = F.softmax(pi / temperature, -1)
    k = torch.multinomial(probs, 1).squeeze(-1)                  # 选分支
    sel_mu = mu[torch.arange(len(k)), k]                         # 取该分支的均值
    sel_sig = logsig[torch.arange(len(k)), k].exp() * math.sqrt(temperature)
    return sel_mu + torch.randn_like(sel_mu) * sel_sig           # 分支内采样


# -----------------------------------------------------------------------------
# 3.1 · 做梦：以及看着梦漂走
# -----------------------------------------------------------------------------
# 闭环（"梦"）：把 M 自己的采样预测当成真实输入再喂回去，反复预测。
# M 就这样生成一段无穷长的想象局，全程没有游戏引擎——这叫"在想象中 rollout"，或者干脆叫"做梦"。
# （V 的解码器只是给我们人看画面用的，循环本身全在 16 维编码空间里跑。）
#
# 下面的实验：只用 4 帧真实画面给 M 热身，然后拔掉现实，
# 用和真实局相同的动作朝前梦 30 步。
# 上排是真实赛道，下排是 M 的梦。然后在 30 个不同的梦上量化偏差——
# 观察误差【先爬升约 10 步然后趋平】：梦偏离了真相，但落进了"另一条合理的圈"。
# 这就是【误差累积(compounding error)】，每一个世界模型都在和这条曲线搏斗。
# -----------------------------------------------------------------------------

DREAM = 30   # 梦的长度（步）


def dream_rollout(mdn, vae, zs, a1h, e, temperature=0.7):
    """在第 e 局的基础上做梦 DREAM 步，返回解码出来的画面序列。"""
    z_seq = zs[e:e + 1].to(device)
    a_seq = a1h[e:e + 1].to(device)
    with torch.no_grad():
        # 用前 4 帧真实编码/动作热身，拿到初始隐藏状态 h
        _, _, _, _, h = mdn(z_seq[:, :4], a_seq[:, :4], None)
        z = z_seq[:, 4:5]        # 第 4 帧编码作为梦的起点
        dream_z = []
        for t in range(4, 4 + DREAM):
            # 用真实动作序列（和真实局走同样的动作），预测下一步
            pi, mu, logsig, _, h = mdn(z, a_seq[:, t:t + 1], h)
            z = sample_mdn(pi[:, 0], mu[:, 0], logsig[:, 0], temperature).unsqueeze(1)
            dream_z.append(z.squeeze(1))
        return vae.decode(torch.cat(dream_z)).cpu()


def show_dream_and_drift(mdn, vae, zs, a1h, frames):
    """可视化：梦 vs 现实，以及 30 个梦上的像素误差曲线。"""
    mdn.eval()
    with torch.no_grad():
        e = 3
        dream_frames = dream_rollout(mdn, vae, zs, a1h, e)
        real_frames = frames[e, 5:5 + DREAM]

        # 在 30 个不同的局上各做一次梦，统计每一步的像素误差
        all_d = []
        for ee in range(30):
            df = dream_rollout(mdn, vae, zs, a1h, ee).numpy()
            all_d.append(np.sqrt(((df - frames[ee, 5:5 + DREAM]) ** 2).sum((1, 2, 3))))
        drift = np.mean(all_d, 0)

        # ---- 图 1：上排真实，下排梦境 ----
        show = [0, 4, 9, 14, 19, 24, 29]
        fig, axes = plt.subplots(2, len(show), figsize=(12, 3.6))
        for i, t in enumerate(show):
            axes[0, i].imshow(real_frames[t])
            axes[0, i].axis("off")
            axes[0, i].set_title(f"t+{t + 1}", fontsize=9, color=MUTED)
            axes[1, i].imshow(dream_frames[t].clamp(0, 1))
            axes[1, i].axis("off")
        axes[0, 0].set_title("real", loc="left", color=TEAL)
        axes[1, 0].set_title("M's dream", loc="left", color=CLAY)
        fig.suptitle("The dream vs reality - same start, same actions", y=1.02)
        plt.tight_layout()
        plt.savefig(out_path("plot_m_dream.png"), dpi=150, bbox_inches="tight")
        if SHOW_PLOTS:
            plt.show()
        plt.close(fig)

        # ---- 图 2：误差累积曲线（实线均值 + 25~75 分位带） ----
        fig, ax = plt.subplots(figsize=(7.5, 3.4))
        lo = np.percentile(all_d, 25, 0)
        hi = np.percentile(all_d, 75, 0)
        ax.plot(range(1, DREAM + 1), drift, color=CLAY, lw=2.5)
        ax.fill_between(range(1, DREAM + 1), lo, hi, color=CLAY, alpha=0.15)
        ax.set_xlabel("dream steps")
        ax.set_ylabel("pixel error vs reality")
        ax.set_title("Compounding error: the dream departs from the truth, then stays gone")
        plt.tight_layout()
        plt.savefig(out_path("plot_m_drift.png"), dpi=150, bbox_inches="tight")
        if SHOW_PLOTS:
            plt.show()
        plt.close(fig)


# =============================================================================
# 4 · C —— 控制器：51 个参数，在梦里训练
# =============================================================================
# 任务：读编码 z，输出动作。
# C 故意做得小得离谱——【一个线性层】：z(16) -> 3 个转向分数，取最大的那个。
# 16*3 个权重 + 3 个偏置 = 51 个参数。
# 哲学（也是论文的哲学）：把智能全放进"理解世界"（V+M 共 188,073 个参数）；
# 如果局势被很好地总结出来了，那么"行动"几乎是小菜一碟。
# C 这么小，本身就是世界模型价值的证明。
#
# 进化策略（不靠梯度训练）：
#   ① 每代随机生成 12 个扰动方向，每个方向正负各试一次（镜像采样：θ+ε 和 θ-ε，
#      免费降方差，因为一对里通常有一个更好）；
#   ② 给这 24 个候选打分；
#   ③ 把 θ 往排名靠前的扰动方向推（基于排名的更新忽略原始分数，这样一次走运的梦不能主导）。
#   另一个技巧：同一代里所有候选都在【同一批梦种子】上评分（同样的起始局、同样的骰子），
#   公平比赛，分数差异才反映【策略】而不是运气。
#
# 然后是"这个领域名字由来的实验"：C 训练期间开的每一局，都是 M 的梦；
# 它收到的每一个分数，都是 M 自己想象的奖励 rhat。训练过程从不碰真实游戏。
# 每代结束后只在真实赛道上【测量】（绝不训练），纯观察。
#
# （来自构建本 notebook 的坦白：我们第一次实现时，是靠解码画面、用像素算术量红车位置来给梦打分。
#  结果 C 学会了【钻评分的空子】——梦里分数稳住，真实驾驶却越来越差。
#  "策略钻模型的漏洞"是世界模型最古老的病：论文在 dream-Doom 里撞上了，我们在这里撞上了。
#  把评分换成 M 学出来的奖励头就修好了。练习 ⑤ 可以让你亲手复现那次灾难。）
# =============================================================================

def dream_return(mdn, zs, a1h, params, seeds, horizon=40, temperature=1.0):
    """
    让 C 在 M 的梦里开车，返回总收益。
    seeds 固定了整批候选面对的梦和骰子——每个候选面对的是【同样的梦】（公平比赛）。
    注意这里的每一步奖励都直接来自 M 的奖励头 rhat，完全没有引擎参与。
    """
    W = torch.tensor(params[:48], dtype=torch.float32, device=device).view(3, Z)
    b = torch.tensor(params[48:], dtype=torch.float32, device=device)
    total = 0.0
    with torch.no_grad():
        for (e, ts) in seeds:
            # 每局固定的随机数生成器。注意 generator 必须建在和张量同一个设备上，
            # 否则在 GPU 上跑 torch.multinomial 会报 "Expected a 'cuda' device type for generator"。
            g = torch.Generator(device=device).manual_seed(ts)
            _, _, _, _, h = mdn(zs[e:e + 1, :4].to(device), a1h[e:e + 1, :4].to(device))
            z = zs[e:e + 1, 4:5].to(device)
            for t in range(horizon):
                # ---- C 的策略：线性层取 argmax（16 -> 3 个分数） ----
                a = int(torch.argmax(W @ z[0, 0] + b))
                ah = F.one_hot(torch.tensor([[a]]), 3).float().to(device)
                # ---- M 前进一步：给出下一编码的分布 + 想象出来的奖励 ----
                pi, mu, logsig, rhat, h = mdn(z, ah, h)
                total += float(rhat[0, 0].clamp(0, 1))     # 用 M 自己打的分数
                probs = F.softmax(pi[0, 0] / temperature, -1)
                k = int(torch.multinomial(probs, 1, generator=g)) # 它的返回值是一个只含单个数字的张量 比如把 tensor([3]) 转成普通的 Python 整数 3
                sig = logsig[0, 0, k].exp() * math.sqrt(temperature)
                z = (mu[0, 0, k] + torch.randn(Z, generator=g, device=device) * sig).view(1, 1, Z)
    return total / len(seeds)

# C 故意做得小得离谱——【一个线性层】：z(16) -> 3 个转向分数，取最大的那个。
# 16*3 个权重 + 3 个偏置 = 51 个参数。
def real_return(vae, params, n_eps=10, horizon=100):
    """
    在【真实赛道】上评估 C（只测量，不训练）。
    注意这里用的是真实引擎 + 真实奖励，而且只做纯前向。
    返回 (平均收益, 标准差)。
    """
    W = torch.tensor(params[:48], dtype=torch.float32, device=device).view(3, Z)
    b = torch.tensor(params[48:], dtype=torch.float32, device=device)
    scores = []
    with torch.no_grad():
        for k in range(n_eps):
            env2 = MiniRacer(seed=1000 + k)            # 用不同的随机种子跑多次
            obs, tot = env2.reset(), 0.0
            for t in range(horizon):
                # 每步先把真实画面编码成 z，再交给 C 决策
                zt, _ = vae.encode(torch.tensor(obs).view(1, 24, 24, 3).to(device))
                a = int(torch.argmax(W @ zt[0] + b))
                obs, r, done = env2.step(a)
                tot += r
            scores.append(tot)
    return float(np.mean(scores)), float(np.std(scores))


def evolve_controller(mdn, vae, zs, a1h, rng):
    """用进化策略在梦里训练 C，返回 (theta, 梦里历史, 真实历史, 基准分)。"""
    #每一代随机生成12个扰动方向 20总共进行20代进化 0.5参数扰动的标准差 0.25参数更新步长
    # 注意，这里的 SIGMA 与之前 MDN 中的高斯分布标准差没有直接关系。
    NPAIR, GENS, SIGMA, LR = 12, 20, 0.5, 0.25   # 12 对镜像扰动 / 20 代 / 扰动尺度 / 步长

    theta = np.zeros(51)                          # C 的初始参数（全 0 = 一直左打） 
    hist_dream, hist_real = [], []
    t0 = time.time()

    base_real, _ = real_return(vae, theta)        # 未训练时的真实成绩（作为基线）
    seeds0 = [(int(rng.integers(0, EPISODES)), int(rng.integers(0, 10 ** 6))) for _ in range(6)]
    hist_dream.append(dream_return(mdn, zs, a1h, theta, seeds0))
    hist_real.append(base_real)

    for gnum in range(GENS):
        # 本代固定的 6 个梦种子：所有候选都在同样的梦上评分
        # 第一个数 e 从哪一局真实历史数据中选择初始状态 第二个数 ts	固定 MDN 后续采样使用的随机数种子
        seeds = [(int(rng.integers(0, EPISODES)), int(rng.integers(0, 10 ** 6))) for _ in range(6)]

        half = np.random.randn(NPAIR, 51) * SIGMA
        noise = np.concatenate([half, -half])     # 镜像采样：正向扰动 + 反向扰动
        # 让24个 Controller 分别在梦里开车
        scores = np.array([dream_return(mdn, zs, a1h, theta + n, seeds) for n in noise])

        # 基于排名的更新权重：把分数排名映射到 [-0.5, 0.5] 左右，忽略分数绝对大小
        ranks = (scores.argsort().argsort() - (len(noise) - 1) / 2) / len(noise)
        theta = theta + LR * (ranks @ noise) / SIGMA

        hist_dream.append(dream_return(mdn, zs, a1h, theta, seeds))
        hist_real.append(real_return(vae, theta, n_eps=6)[0])   # 只测量，不训练
        print(f"gen {gnum + 1:2d}  dream {hist_dream[-1]:6.2f}   real {hist_real[-1]:6.2f}")

    print(f"C evolved in {time.time() - t0:.0f}s")
    return theta, hist_dream, hist_real, base_real


# =============================================================================
# 5 · 验收：梦里练车，现实有技能
# =============================================================================

def show_verdict(vae, theta, hist_dream, hist_real, base_real):
    """
    左图：梦里分数（金）和真实分数（青）随代数的变化——整篇论文浓缩在一张图里。
          真实曲线只在【测量】，却一路爬升：在想象中学到的技能，出现在了现实里。
    右图：柱状对比。untrained = θ=0（一直左打，贴着路缘）；
          random = 随机 51 参数控制器的平均；trained in the dream = 我们的 C。

    返回值：一个字典，包含最终的三组成绩，供 main() 写结果文件用。
    """
    # 最终的真实成绩 + 随机基线
    trained_real, trained_std = real_return(vae, theta)
    rand_scores = [real_return(vae, np.random.randn(51) * 0.5, n_eps=3)[0] for _ in range(4)]
    print(f"\nreal-track return (100 steps)  |  untrained: {base_real:.1f}   "
          f"random: {np.mean(rand_scores):.1f}   "
          f"dream-trained: {trained_real:.1f} ± {trained_std:.1f}")

    # 横轴直接按历史记录长度来（第 0 个点是初始状态，之后每代一个点），避免硬编码代数
    xs = range(len(hist_dream))

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1.5, 1]})
    # 左：两条曲线
    axes[0].plot(xs, hist_dream, color=GOLD, lw=2,
                 marker="o", ms=3.5, label="score inside the dream")
    axes[0].plot(xs, hist_real, color=TEAL, lw=2.5,
                 marker="o", ms=4, label="score on the REAL track")
    axes[0].legend(frameon=False, loc="lower right")
    axes[0].set_xlabel("generation")
    axes[0].set_ylabel("return")
    axes[0].set_title("Practice happens in the dream - skill shows up on the track")

    # 右：柱状对比（带误差棒）
    bars = axes[1].bar(["untrained", "random\ncontrollers", "trained in\nthe dream"],
                       [base_real, float(np.mean(rand_scores)), trained_real],
                       color=[MUTED, GOLD, TEAL], width=0.62)
    axes[1].errorbar(2, trained_real, yerr=trained_std, color=INK, capsize=5, lw=1.5)
    axes[1].set_ylabel("return on the REAL track")
    axes[1].set_title("...and it transfers")
    for b in bars:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2,
                     f"{b.get_height():.1f}", ha="center", color=INK,
                     fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path("plot_c_verdict.png"), dpi=150, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)

    return {
        "untrained": float(base_real),
        "random": float(np.mean(rand_scores)),
        "dream_trained": float(trained_real),
        "dream_trained_std": float(trained_std),
    }


# =============================================================================
# 主流程：按 1 -> 2 -> 3 -> 4 -> 5 的顺序把整条流水线跑一遍
# =============================================================================

def main():
    print("输出目录:", OUTPUT_DIR)

    # ---------- 1 · 世界与数据 ----------
    env = MiniRacer(seed=SEED)
    frames, actions, rewards = collect_dataset(env)
    print(f"dataset: {EPISODES} episodes x {T} steps = {EPISODES * T:,} frames "
          f"({frames.nbytes / 1e6:.0f} MB)")
    show_dataset_samples(frames) #挑数据中的8帧进行显示

    # 把原始数据集存到 output 目录，方便后续单独加载分析（.npz 比 156MB 的 npy 三件套好管理）
    np.savez_compressed(out_path("dataset.npz"), frames=frames,
                        actions=actions, rewards=rewards,
                        track=env.track)
    print("已保存数据集:", out_path("dataset.npz"))

    # 准备张量（整份数据集 + 空赛道参考图）
    flat = torch.tensor(frames.reshape(-1, 24, 24, 3))
    track_t = torch.tensor(env.track).to(device)      # 空赛道：用于计算"哪些像素在动"

    # ---------- 2 · V：视觉 ----------
    vae = train_vae(flat, track_t)
    show_vae_report(vae, flat, frames)
    torch.save(vae.state_dict(), out_path("vae.pt"))
    print("已保存 V 权重:", out_path("vae.pt"))

    # ---------- 3 · M：记忆 ----------
    zs = encode_dataset(vae, flat)                    # 用 V 把全部帧编码成 z
    a1h = F.one_hot(torch.tensor(actions), 3).float()  # 动作 one-hot，形状 (E,T,3)
    rew = torch.tensor(rewards)
    mdn = train_mdn(zs, a1h, rew)
    show_dream_and_drift(mdn, vae, zs, a1h, frames)
    torch.save(mdn.state_dict(), out_path("mdn.pt"))
    print("已保存 M 权重:", out_path("mdn.pt"))

    # ---------- 4 · C：控制器（在梦里进化） ----------
    rng = np.random.default_rng(SEED)
    theta, hist_dream, hist_real, base_real = evolve_controller(mdn, vae, zs, a1h, rng)
    np.save(out_path("controller_theta.npy"), theta)
    print("已保存 C 参数:", out_path("controller_theta.npy"))

    # ---------- 5 · 验收 ----------
    verdict = show_verdict(vae, theta, hist_dream, hist_real, base_real)

    # ---------- 结果汇总 ----------
    summary = {
        "config": {"seed": SEED, "Z": Z, "K": K, "H": H,
                   "episodes": EPISODES, "steps": T, "dream_len": DREAM},
        "verdict": verdict,
        "history": {"dream": [float(v) for v in hist_dream],
                    "real": [float(v) for v in hist_real]},
        "params": {"vae": sum(p.numel() for p in vae.parameters()),
                   "mdn": sum(p.numel() for p in mdn.parameters()),
                   "controller": len(theta)},
    }
    with open(out_path("results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("已保存结果汇总:", out_path("results.json"))
    print("\n全部产物已写入:", OUTPUT_DIR)


if __name__ == "__main__":
    main()


# =============================================================================
# 你刚刚学到了什么（对应 notebook 第 5 节）
# =============================================================================
# · V 学会了"看"：1728 像素 -> 16 个数 -> 1728 像素，编码之间是平滑的。
#   你遇到了自编码器、变分那一下（区间、重参数化、KL 项）、卷积——
#   外加两条一线经验：给"会动的东西"加权，以及把解码器在流形附近也训练上。
# · M 学会了"想象"——还有"打分"：一个 GRU，被门控的卡片把隐藏方向带过 150 步；
#   一个混合密度头，把真实岔路的两个分支都保活而不是平均掉；
#   再加一个奖励头，让梦能给你评分。你合上了闭环，并看到【误差累积】——
#   梦从真相漂走，漂进它自己那条合理的圈。
# · C——51 个参数，用进化策略训练（镜像、基于排名、公共随机种子）——训练期间从没开过真实赛道。
#   它只在 M 的梦里练习，只被 M 想象的奖励评分……然后技能【迁移】过来了：2.4 -> 47.7（满分 100）。
#
# 这就是 Ha & Schmidhuber (2018)——第一个世界模型——的缩小版，
# 在你自己机器上，只用了单一一套随机游玩的数据。
#
# 练习题（每一个都会弄坏某个东西，而且教训明确）：
#   1. 把 dream_return 里的 temperature 调到 1.5，迁移变好还是崩掉？再调到 0.3——
#      为什么"更容易的梦"会训出"更差的真实司机"？（提示：太稳的梦里 C 能依赖哪些怪癖？）
#   2. 更长的梦：把 DREAM 从 30 提到 100，梦里的车从哪个时间点开始彻底开出赛道？
#      这说明你最多能安全地在多长的梦里训练？
#   3. 饿死编码：把 Z 设成 4 重跑第 2 节——V 先丢掉什么，赛道还是车？为什么？
#   4. 干掉菜单：把 K 设成 1（单个高斯，没有混合）。重跑 M，并且只用 1 帧热身做梦，
#      此时顺/逆时针的硬币还是秘密。看看"平均的未来"会对梦里的车做什么。
#   5. 复现我们的作弊灾难：把 dream_return 里的奖励头换成对解码画面的像素算术
#      （找到红车像素、量它到半径 8 的距离）——然后看着梦里分数稳住、真实驾驶崩掉。
#      你就亲手复现了世界模型最古老的失败模式，而且永远不会忘。
# =============================================================================
