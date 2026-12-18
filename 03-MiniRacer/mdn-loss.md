# 补充：MDN 的负对数似然与 logsumexp

> 本页解释 `mini_world_models_cn.py` 中 `mdn_loss` 的来龙去脉：混合高斯的概率密度、最大似然、负对数似然，以及为什么最后落到 `logsumexp`。

```python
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
```

### 解释

**这段代码的核心目的，就是计算真实的下一时刻编码** `target`**，在 MDN 预测出的混合高斯分布中的概率密度，然后通过最大化这个概率密度来训练网络。**

完整的数学公式是：

\[ \boxed{ L=-\log\left[ \sum_{k=1}^{K} \pi_k\mathcal N (y;\mu_k,\Sigma_k) \right] } \]

下面我们一边推导公式，一边对应代码。

### 第 1 步：用全概率公式写出目标的概率密度 $p(y)$

混合密度网络（MDN）假设真实目标 $y$ 是通过“两步走”生成的：

1. **先选分量**：以概率 $\pi_k$ 选中第 $k$ 个高斯分布（记为事件 $z = k$），满足 $\sum_{k=1}^K \pi_k = 1$。
2. **再生成数据**：在选中第 $k$ 个高斯的条件下，生成 $y$ 的概率密度为 $p(y \mid z=k) = \mathcal{N}(y; \mu_k, \Sigma_k)$。

在实际训练时，我们只看得到真实值 $y$，并不知道它具体是由哪一个高斯分量生成的。因此根据**全概率公式**，把所有 $K$ 种可能性的概率加起来，就得到 $y$ 的总概率密度：

$$p(y) = \sum_{k=1}^{K} P(z=k) \, p(y \mid z=k) = \sum_{k=1}^{K} \pi_k \mathcal{N}(y; \mu_k, \Sigma_k)$$

### 第 2 步：最大似然估计（MLE）

训练网络的目的，就是调整网络输出的参数（$\pi_k, \mu_k, \Sigma_k$），让真实发生的样本 $y$ 出现的概率密度 $p(y)$ **越大越好**：

$$\max \; p(y) = \max \left[ \sum_{k=1}^{K} \pi_k \mathcal{N}(y; \mu_k, \Sigma_k) \right]$$

### 第 3 步：取对数并加负号，转为最小化 Loss

1. **取对数（$\log$）**：因为 $\log$ 是单调递增函数，最大化 $p(y)$ 等价于最大化 $\log p(y)$。取对数既能把整个数据集上的连乘变成连加，又能防止概率太小导致数值下溢。
2. **加负号（$-$）**：深度学习优化器（如 Adam、SGD）默认做的是**梯度下降（求最小值）**，所以加一个负号，把“最大化对数似然”变成“最小化负对数似然（NLL）”。

这样就直接得到了图中的最终公式：   

$$L = -\log \left[ \sum_{k=1}^{K} \pi_k \mathcal{N}(y; \mu_k, \Sigma_k) \right]$$

### 和你前面代码里的 `log_softmax` 是怎么对应上的？

在写代码时，直接算 $\pi_k \mathcal{N}(y; \mu_k, \Sigma_k)$ 很容易下溢成 `0`。所以工程上会利用恒等式 $A = \exp(\log A)$，把公式改写成：

$$L = -\log \sum_{k=1}^{K} \exp\Big( \underbrace{\log \pi_k}_{\text{F.log\_softmax(pi, -1)}} + \underbrace{\log \mathcal{N}(y; \mu_k, \Sigma_k)}_{\text{logp.sum(-1)}} \Big)$$

外层的 $-\log \sum \exp(\cdot)$ 在 PyTorch 里就是 `-torch.logsumexp(logp, dim=-1)`，这和你前面看到的几行代码正好严丝合缝地串在一起。

这一步其实包含两个小问题：**为什么会下溢**，以及**套一层 $\exp(\log A)$ 到底是怎么救命的**。用具体数字走一遍就完全清楚了。

### 1. 为什么直接算会下溢成 0？

假设你的隐变量 $y$ 是 32 维的，每个维度上的概率密度大概是 $0.05$。 因为多元高斯是各维度相乘，总概率密度就是：

$\mathcal{N}(y) = 0.05^{32} \approx 2.3 \times 10^{-42}$

PyTorch 默认使用 32 位浮点数（`float32`），它能表示的最小正数大约是 $1.4 \times 10^{-45}$（正常精度下限是 $1.2 \times 10^{-38}$）。只要维度稍微高一点，或者预测稍微偏一点，$\pi_k \mathcal{N}_k$ 就会直接被计算机当成 **`0.0`**。

一旦所有分量都下溢成 `0.0`，外层再取对数 $\log(0 + 0 + \dots + 0) = -\infty$，梯度瞬间就炸成 `NaN` 了。

### 2. $A = \exp(\log A)$ 是怎么把公式变过去的？

先把每个分量的加权概率记作 $A_k = \pi_k \mathcal{N}_k$。

- 因为 $e^{\ln x} = x$，所以恒有：

  $A_k = \exp(\log A_k)$

- 再把 $\log A_k$ 里的乘法拆成加法：

  $\log A_k = \log(\pi_k \mathcal{N}_k) = \log \pi_k + \log \mathcal{N}_k$

- 代回原公式 $-\log \sum_k A_k$，就变成了：

  $-\log \sum_{k=1}^{K} \exp\big(\underbrace{\log \pi_k + \log \mathcal{N}_k}_{记作 \, a_k}\big)$

### 3. 核心疑问：$\exp(\log A)$ 算出来不还是 $A$ 吗，为什么就不会下溢了？

如果你在代码里傻傻地写 `torch.log(torch.sum(torch.exp(a)))`，**确实还是会下溢成 0**。

之所以费劲改写成 $\log \sum \exp(a_k)$ 的形式，是为了能调用 **`torch.logsumexp`**，它在底层用了一个极其巧妙的**平移技巧**：

> **核心思想**：在算 $\exp$ 之前，先把所有 $a_k$ 都减去其中的最大值 $m = \max(a_k)$，算完再加回来。

$\log \sum_k e^{a_k} = m + \log \sum_k e^{a_k - m}$

**用具体数字验证一下：** 假设有 2 个高斯分量，直接算概率已经小到 `float32` 存不下了，但在对数空间里它们只是两个普通的负数：

- $a_1 = -1000$

- $a_2 = -1001$

- **如果不平移直接算**：$e^{-1000} \to 0$，$e^{-1001} \to 0$，最后算出 $\log(0 + 0) = -\infty$（崩溃）。

- **用 `logsumexp` 平移后**：最大值 $m = -1000$，两项都减去 $-1000$：

  $-1000 + \log\big(e^{0} + e^{-1}\big) = -1000 + \log(1 + 0.368) \approx -999.69$

通过这招，指数里最大的那一项永远是 $e^0 = 1$，彻底避免了下溢成 0，算出来的 Loss 和梯度都完全精确。这就是为什么在代码里必须全程保持对数形式（`logp.sum(-1) + F.log_softmax(pi, -1)`），最后一步交给 `torch.logsumexp` 来收尾。