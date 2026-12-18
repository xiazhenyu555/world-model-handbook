"""MiniRacer 梦境诊断与多步微调。直接运行读取修复版权重，--train 重新微调。"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import mini_world_models_cn as course
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "output"
DEST = ROOT / "output_fixed"
WEIGHTS = DEST / "mdn_multistep.pt"
DEVICE = course.device
HISTORY = 5
STEPS = 30
COLUMNS = [1, 5, 10, 15, 20, 25, 30]
TRAIN_SEED = 2026
TEST_ENV_SEED = 84321
TEST_ACTION_SEED = 45821
SAMPLE_SEEDS = [101, 102, 103, 104, 105]


def source_hashes():
    return {name: hashlib.sha256((SOURCE / name).read_bytes()).hexdigest()
            for name in ("vae.pt", "mdn.pt", "dataset.npz")}


def load_model(model, name):
    weights = torch.load(SOURCE / name, map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    return model.to(DEVICE).eval()


def action_tokens(actions):
    indices = torch.as_tensor(actions, dtype=torch.long, device=DEVICE)
    return F.one_hot(indices, 3).float()


@torch.no_grad()
def encode(vae, frames):
    # 返回分布参数。取均值可固定起点，采样则用来复现原版策略。
    flat = frames.flatten(0, 1)
    pairs = [vae.encode(part) for part in flat.split(2048)]
    means, logvars = zip(*pairs)
    shape = (*frames.shape[:2], course.Z)
    return torch.cat(means).reshape(shape), torch.cat(logvars).reshape(shape)


def expected_code(logits, centers):
    # 对五个高斯中心按概率加权。输出一个点估计，保留批次维和时间维。
    weights = logits.softmax(dim=-1).unsqueeze(-1)
    return (weights * centers).sum(dim=2)


def forecast(model, history, actions, *, sample=False):
    """模型只能看到前 5 帧，后续只有动作。训练和测试共用这段闭环计算。"""
    if history.shape[1] != HISTORY or actions.shape[1] < HISTORY:
        raise ValueError("需要 5 帧历史和至少 5 个动作")
    start = HISTORY - 1
    warmup = model(history[:, :start], actions[:, :start])
    hidden = warmup[-1]
    current = history[:, start:]
    predictions, rewards = [], []
    for t in range(start, actions.shape[1]):
        logits, centers, logstd, reward, hidden = model(current, actions[:, t:t+1], hidden)
        if sample:
            current = course.sample_mdn(
                logits[:, 0], centers[:, 0], logstd[:, 0], temperature=0.7
            ).unsqueeze(1)
        else:
            current = expected_code(logits, centers)
        predictions.append(current)
        rewards.append(reward)
    return torch.cat(predictions, 1), torch.cat(rewards, 1), warmup


def fine_tune(model, means, actions, rewards):
    """只更新 M。每个训练窗口包含 5 帧真实历史和 6、12 或 30 帧监督目标。"""
    torch.manual_seed(TRAIN_SEED)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0015)
    episodes, length = means.shape[:2]
    batch_size = 192
    for step in range(1600):
        if step == 1200:
            optimizer.param_groups[0]["lr"] = 0.0004
        horizon = 6 if step < 400 else (12 if step < 1000 else STEPS)
        episode = torch.randint(episodes, (batch_size,), device=DEVICE)
        starts = torch.randint(length - HISTORY - horizon + 1, (batch_size,), device=DEVICE)
        # 原图从每局的开头做梦。保留 1/4 开局窗口，其余起点在全局随机选取。
        starts[:batch_size // 4] = 0
        times = starts[:, None] + torch.arange(HISTORY + horizon, device=DEVICE)
        codes = means[episode[:, None], times]
        controls = actions[episode[:, None], times[:, :-1]]
        scores = rewards[episode[:, None], times[:, :-1]]

        predicted, predicted_reward, warmup = forecast(model, codes[:, :HISTORY], controls)
        logits, centers, logstd, warm_reward, _ = warmup
        loss = 0.001 * course.mdn_loss(logits, centers, logstd, codes[:, 1:HISTORY])
        loss = loss + F.mse_loss(warm_reward, scores[:, :HISTORY-1])
        # 真实未来只作为监督。每步都保留梯度，后续误差能修正较早的预测。
        for j in range(horizon):
            loss = loss + F.mse_loss(predicted[:, j], codes[:, HISTORY+j])
            loss = loss + F.mse_loss(predicted_reward[:, j], scores[:, HISTORY-1+j])
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if (step + 1) % 200 == 0:
            print(f"step {step+1:4d}  horizon {horizon:2d}  loss/step {loss.item()/horizon:.5f}",
                  flush=True)
    model.eval()


def car_location(images):
    # 2×2 是环境中红车的大小。背景的 R-G 很小，红车的 R-G 为 0.72。
    contrast = images[..., 0] - images[..., 1]
    scores = F.avg_pool2d(contrast.flatten(0, 1).unsqueeze(1), 2, stride=1)
    index = scores.flatten(1).argmax(1)
    width = scores.shape[-1]
    xy = torch.stack([index % width, index // width], dim=-1)
    return xy.reshape(*images.shape[:2], 2).float(), contrast


def metrics(images, truth):
    xy, contrast = car_location(images)
    target_xy, _ = car_location(truth)
    distance = (xy - target_xy).norm(dim=-1)
    # 颜色阈值是这里的诊断约定。位置、可见性和远处重影分别计量。
    visible = contrast.flatten(2).amax(-1) > 0.3
    row = torch.arange(images.shape[2], device=images.device).view(1, 1, -1, 1)
    col = torch.arange(images.shape[3], device=images.device).view(1, 1, 1, -1)
    radius_sq = (col - xy[..., 0, None, None] - 0.5).square()
    radius_sq = radius_sq + (row - xy[..., 1, None, None] - 0.5).square()
    ghost = ((radius_sq > 9) & (contrast > 0.3)).flatten(2).any(-1)
    return {
        "pixel_l2": (images - truth).flatten(2).norm(dim=2),
        "position_px": distance,
        "visible_pct": 100 * visible.float(),
        "visible_near_pct": 100 * (visible & (distance <= 2)).float(),
        "distant_red_pct": 100 * ghost.float(),
    }


def summarize(trials):
    summary = {}
    for name in trials[0]:
        scores = torch.stack([trial[name] for trial in trials])
        summary[name] = {
            "mean": scores.mean().item(),
            "by_step": scores.mean(dim=(0, 1)).tolist(),
            "trial_means": scores.mean(dim=(1, 2)).tolist(),
        }
    return summary

@torch.no_grad()
def evaluate(vae, original, fixed, frames, controls, seeds):
    """三类对照：只重建、逐步看真帧、仅用开头五帧自由预测。"""
    truth = frames[:, HISTORY:HISTORY+STEPS]
    controls = controls[:, :HISTORY-1+STEPS]
    means, logvars = encode(vae, frames[:, :HISTORY+STEPS])
    history = means[:, :HISTORY]
    stats, rows = {}, {"Real": truth}

    def record(name, codes):
        images = vae.decode(codes.flatten(0, 1)).reshape_as(truth)
        stats.setdefault(name, []).append(metrics(images, truth))
        rows.setdefault(name, images)

    record("V only", means[:, HISTORY:])
    logits, centers, *_ = original(means[:, :-1], controls)
    record("One step", expected_code(logits, centers)[:, HISTORY-1:])
    for seed in seeds:
        torch.manual_seed(seed)
        sampled_future = means[:, HISTORY:] + torch.randn_like(means[:, HISTORY:]) * (
            logvars[:, HISTORY:] * 0.5
        ).exp()
        record("V sampled", sampled_future)
        torch.manual_seed(seed)
        sampled = history + torch.randn_like(history) * (logvars[:, :HISTORY] * 0.5).exp()
        # 为两组设置相同的 M 随机起点，单独考察 V 的随机性。
        torch.manual_seed(seed + 1000)
        record("Original", forecast(original, sampled, controls, sample=True)[0])
        torch.manual_seed(seed + 1000)
        record("Mean V", forecast(original, history, controls, sample=True)[0])
    record("Mean V+M", forecast(original, history, controls)[0])
    record("Multi-step", forecast(fixed, history, controls)[0])
    return {key: summarize(values) for key, values in stats.items()}, rows


def plot_dream(rows):
    labels = ["Real", "V only", "Original", "Mean V+M", "Multi-step"]
    fig, axes = plt.subplots(len(labels), len(COLUMNS), figsize=(12.6, 8.0))
    fig.subplots_adjust(left=0.125, right=0.99, top=0.89, bottom=0.06, hspace=0.1, wspace=0.06)
    for row, label in enumerate(labels):
        for col, step in enumerate(COLUMNS):
            ax = axes[row, col]
            ax.imshow(rows[label][0, step-1].cpu().clamp(0, 1), interpolation="nearest")
            ax.axis("off")
            if row == 0:
                ax.set_title(f"t+{step}", fontsize=11)
            if col == 0:
                ax.text(-0.08, 0.5, label, transform=ax.transAxes, ha="right", va="center",
                        fontweight="bold", color=course.TEAL if row == 4 else course.INK)
    fig.suptitle("MiniRacer   /   Episode 3   /   Same action sequence", fontsize=16)
    fig.text(0.5, 0.018, "V only uses the true frame. The last three rows see only frames 0-4 and actions.",
             ha="center", fontsize=10, color=course.MUTED)
    fig.savefig(DEST / "plot_m_dream.png", dpi=150)
    plt.close(fig)


def plot_drift(stats):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3))
    colors = {"Original": course.CLAY, "Mean V+M": "#62728F", "Multi-step": course.TEAL}
    for ax, key, title in zip(axes, ["position_px", "visible_near_pct"],
                              ["Position error (pixels)", "Visible and within 2 pixels (%)"]):
        for name, color in colors.items():
            ax.plot(range(1, STEPS+1), stats[name][key]["by_step"], color=color, lw=2.2, label=name)
        ax.set_title(title)
        ax.set_xlabel("Prediction step")
        ax.grid(axis="y", alpha=0.2)
        ax.set_xlim(1, STEPS)
        ax.set_ylim(bottom=0)
    axes[1].set_ylim(0, 103)
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(DEST / "plot_m_drift.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="从原始 M 权重重新微调")
    args = parser.parse_args()
    if DEST.resolve() == SOURCE.resolve():
        raise RuntimeError("输出目录必须与原目录分开")
    DEST.mkdir(exist_ok=True)
    hashes = source_hashes()
    vae = load_model(course.ConvVAE(), "vae.pt")
    original = load_model(course.MDNRNN(), "mdn.pt")
    fixed = load_model(course.MDNRNN(), "mdn.pt")
    with np.load(SOURCE / "dataset.npz") as data:
        frames = torch.as_tensor(data["frames"], device=DEVICE)
        controls = action_tokens(data["actions"])
        rewards = torch.as_tensor(data["rewards"], device=DEVICE)
    if args.train or not WEIGHTS.exists():
        means, _ = encode(vae, frames)
        fine_tune(fixed, means, controls, rewards)
        temporary = WEIGHTS.with_suffix(".tmp")
        torch.save({"model": fixed.state_dict(), "sources": hashes}, temporary)
        temporary.replace(WEIGHTS)
    else:
        checkpoint = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
        if checkpoint["sources"] != hashes:
            raise ValueError("原数据或权重发生变化，请加 --train 重新微调")
        fixed.load_state_dict(checkpoint["model"])

    demo_stats, demo = evaluate(vae, original, fixed, frames[3:4], controls[3:4], SAMPLE_SEEDS[:1])
    plot_dream(demo)
    # 独立测试集只参与评价。真实未来和环境内部状态不会送入自由预测分支。
    test_frames, test_actions, _ = course.collect_dataset(
        course.MiniRacer(seed=TEST_ENV_SEED), seed=TEST_ACTION_SEED
    )
    test_stats, _ = evaluate(vae, original, fixed,
                             torch.as_tensor(test_frames[:, :HISTORY+STEPS], device=DEVICE),
                             action_tokens(test_actions), SAMPLE_SEEDS)
    plot_drift(test_stats)
    result = {
        "sources": hashes, "device": str(DEVICE), "torch": str(torch.__version__),
        "test_episodes": len(test_frames), "env_seed": TEST_ENV_SEED,
        "action_seed": TEST_ACTION_SEED, "sample_seeds": SAMPLE_SEEDS,
        "train_seed": TRAIN_SEED, "steps": STEPS, "demo_episode_3": demo_stats,
        "test": test_stats,
    }
    (DEST / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    for name, group in test_stats.items():
        print(name, {key: round(value["mean"], 3) for key, value in group.items()})
    print("Output:", DEST)


if __name__ == "__main__":
    main()
