## 第十四章：训练策略

> 一个统一的多模态模型需要同时学会"看图说话"和"听话画图"两种截然不同的能力。如何设计训练策略使两者不互相干扰，是 Janus 成功的关键。本章从 VQ 模型的损失函数、多阶段训练策略和 Janus-Pro 的扩展改进三个维度进行分析。

### VQ 模型的损失设计

Janus 的图像生成依赖预训练的 VQ tokenizer。`ModelArgs` 定义了关键的训练超参数：

```python
# 文件: janus/models/vq_model.py L31-44
@dataclass
class ModelArgs:
    codebook_size: int = 16384
    codebook_embed_dim: int = 8
    codebook_l2_norm: bool = True
    codebook_show_usage: bool = True
    commit_loss_beta: float = 0.25
    entropy_loss_ratio: float = 0.0
    encoder_ch_mult: List[int] = field(default_factory=lambda: [1, 1, 2, 2, 4])
    decoder_ch_mult: List[int] = field(default_factory=lambda: [1, 1, 2, 2, 4])
    z_channels: int = 256
    dropout_p: float = 0.0
```

几个值得深入探讨的设计选择：

**codebook_size=16384**：这意味着每个空间位置可以选择 16384 种离散表示之一。这个数字比早期 VQ-VAE（通常 512-8192）大得多，提供了更精细的图像细节表达能力，但也增加了 codebook 利用率不均匀的风险。

**codebook_embed_dim=8**：embedding 维度只有 8，远小于常见的 32 或 64。这是一种"窄瓶颈"设计——迫使模型在极低维度的空间中完成图像的离散表示，鼓励 codebook 学到更加紧凑和有区分度的编码。

**codebook_l2_norm=True**：对 codebook embedding 做 L2 归一化，使所有 code 落在单位球面上。这防止了某些 code 的范数持续增大而"吸引"所有输入的 codebook 坍缩问题。

### 三种损失函数

VQ 训练涉及三个损失项，定义在 `VectorQuantizer.forward()` 中：

```python
# 文件: janus/models/vq_model.py L266-270
if self.training:
    vq_loss = torch.mean((z_q - z.detach()) ** 2)
    commit_loss = self.beta * torch.mean((z_q.detach() - z) ** 2)
    entropy_loss = self.entropy_loss_ratio * compute_entropy_loss(-d)
```

**VQ loss**（码本损失）：`torch.mean((z_q - z.detach()) ** 2)`。这个损失让 codebook embedding 向编码器输出靠拢。`z.detach()` 阻止梯度流向编码器，使得这个损失只更新 codebook。

**Commitment loss**（承诺损失）：`beta * torch.mean((z_q.detach() - z) ** 2)`。方向相反——让编码器输出向选定的 codebook entry 靠拢。`beta=0.25` 控制了编码器"承诺"于当前选择的 code 的强度。如果 beta 过大，编码器会过于保守，不愿探索新的 code；过小则编码器输出会在 code 之间不稳定地跳动。

**Entropy loss**（熵损失）：鼓励 codebook 的利用率均匀。默认 `entropy_loss_ratio=0.0`，即不启用。

```python
# 文件: janus/models/vq_model.py L450-463
def compute_entropy_loss(affinity, loss_type="softmax", temperature=0.01):
    flat_affinity = affinity.reshape(-1, affinity.shape[-1])
    flat_affinity /= temperature
    probs = F.softmax(flat_affinity, dim=-1)
    log_probs = F.log_softmax(flat_affinity + 1e-5, dim=-1)
    avg_probs = torch.mean(target_probs, dim=0)
    avg_entropy = -torch.sum(avg_probs * torch.log(avg_probs + 1e-5))
    sample_entropy = -torch.mean(torch.sum(target_probs * log_probs, dim=-1))
    loss = sample_entropy - avg_entropy
    return loss
```

这个损失函数的设计很精巧：它计算"样本级熵"和"全局平均熵"的差值。当所有样本都使用同一组 code 时，sample_entropy 高但 avg_entropy 也高，差值小；当不同样本使用不同 code 但每个样本内部很集中时，差值才会最小化。`temperature=0.01` 让 softmax 分布更加尖锐，强化了这种区分效果。

### Straight-Through Estimator

VQ 的一个核心技术难点是离散化操作（argmin）不可微分。解决方案是经典的 straight-through estimator：

```python
# 文件: janus/models/vq_model.py L273
z_q = z + (z_q - z).detach()
```

这行代码的效果是：前向传播时使用量化后的 `z_q`，反向传播时梯度直接穿过量化步骤传给编码器的 `z`。这等价于假设量化操作的梯度为恒等映射。

### 多阶段训练策略

根据论文描述和代码结构，Janus 的训练分为多个阶段：

**阶段一：VQ tokenizer 预训练**。独立训练 VQ 模型（Encoder + Decoder + Codebook），使其能够高质量地重建图像。这个阶段只涉及 `vq_model.py` 中的组件，使用标准的重建损失 + VQ 损失。训练完成后 VQ 模型的权重被冻结。

**阶段二：视觉编码器 + Aligner 预训练**。冻结 LLM 和 VQ 模型，只训练 vision_model（SigLIP）和 aligner（MLP 投影器）。这一阶段使用大量的图文对数据，让视觉特征与语言空间对齐。

**阶段三：全模型微调**。解冻所有组件，在混合了理解和生成任务的数据上进行端到端微调。理解任务使用标准的自回归语言建模损失（下一个 token 预测），生成任务同样使用自回归损失，但预测的是图像 VQ token 而非文本 token。

这种分阶段策略的核心思想是**逐步增加优化的复杂度**。先训练最底层的视觉表示，再训练跨模态对齐，最后才进行全局微调。如果一开始就端到端训练，LLM 的随机梯度可能破坏视觉编码器已有的良好表示。

### 模型架构中的训练线索

代码中有几处暗示了训练相关的设计：

```python
# 文件: janus/models/modeling_vlm.py L214-216
self.gen_embed = torch.nn.Embedding(
    gen_vision_config.params.image_token_size, gen_vision_config.params.n_embed
)
```

`gen_embed` 是一个独立的 Embedding 层，将 VQ code（0-16383）映射到低维空间。这与 LLM 自带的 token embedding 是分开的，避免了文本 token 和图像 token 的 embedding 空间互相干扰。

`vision_head` 的两层 MLP 结构（Linear → GELU → Linear）也是训练中的考量：中间加一层非线性变换，比单层 Linear 有更好的拟合能力，但又不至于过于复杂导致训练不稳定。

### Janus-Pro 的扩展改进

Janus-Pro 在训练策略上做了三方面改进：

**优化的训练策略**：对训练阶段进行了更精细的划分，在预训练阶段使用了更大的学习率和更长的训练周期。对理解和生成任务的损失权重进行了更仔细的平衡调优。

**扩展训练数据**：Janus-Pro 使用了显著更多的图文对数据（理解侧）和文生图数据（生成侧）。数据的多样性和质量是多模态模型性能的关键瓶颈，Janus-Pro 在这方面投入了大量资源。

**模型规模扩展**：从 1.3B 扩展到 7B 参数。更大的 LLM backbone 提供了更强的语言理解和推理能力，间接提升了视觉理解和生成的质量。值得注意的是，视觉编码器（SigLIP）和 VQ 模型的大小基本保持不变——性能提升主要来自更强的"大脑"（LLM），而非更好的"眼睛"（视觉编码器）。

### 设计权衡与局限

当前的训练代码并未开源，这限制了社区对训练策略的深入理解和复现。从发布的模型配置来看，`dropout_p=0.0` 表明训练时不使用 dropout——这在大规模预训练中是常见的做法（数据量足够大时 dropout 反而会降低模型容量的利用效率），但可能不适合小规模数据上的微调。

`entropy_loss_ratio=0.0` 表明默认配置不使用熵损失来促进 codebook 利用率。这意味着 Janus 依赖 L2 归一化和足够大的 codebook 来自然地获得良好的利用率，而不是通过额外的损失项强制约束。这种做法更简洁，但在 codebook 较小或训练数据分布不均时可能导致部分 code 被浪费。

### 本章小结

Janus 的训练策略围绕"分阶段、分组件"的核心思想展开。VQ tokenizer 独立预训练后冻结；视觉编码器和 aligner 在第二阶段对齐到语言空间；全模型微调在混合任务数据上完成最终训练。VQ 损失由码本损失、承诺损失和可选的熵损失三部分组成，通过 straight-through estimator 绕过离散化的不可微问题。Janus-Pro 通过更优的训练策略、更多的数据和更大的模型规模，在不改变核心架构的情况下实现了显著的性能提升。
