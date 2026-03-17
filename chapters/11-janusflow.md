## 第十一章：Rectified Flow 架构

> 基础版 Janus 通过 VQ tokenizer 将图像离散化，然后自回归生成。JanusFlow 则提出了一条全新的技术路线——用 rectified flow（整流流）替代 VQ 离散化，在连续像素空间直接进行图像生成。这一改变看似简单，却引发了模型架构的一系列深层重构。

### MultiModalityConfig 的差异

JanusFlow 的配置结构与基础 Janus 有着根本性的不同。基础版围绕"理解编码器 + 生成 VQ 编码器"组织，而 JanusFlow 将视觉组件重新划分为三类：

```python
# 文件: janus/janusflow/models/modeling_vlm.py L96-116
class MultiModalityConfig(PretrainedConfig):
    model_type = "multi_modality"
    vision_und_enc_config: VisionUnderstandEncoderConfig
    language_config: LlamaConfig

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        vision_und_enc_config = kwargs.get("vision_und_enc_config", {})
        self.vision_und_enc_config = VisionUnderstandEncoderConfig(**vision_und_enc_config)
        vision_gen_enc_config = kwargs.get("vision_gen_enc_config", {})
        self.vision_gen_enc_config = VisionGenerationEncoderConfig(**vision_gen_enc_config)
        vision_gen_dec_config = kwargs.get("vision_gen_dec_config", {})
        self.vision_gen_dec_config = VisionGenerationDecoderConfig(**vision_gen_dec_config)
```

三种配置对应三个视觉组件：`vision_und_enc`（理解编码器）、`vision_gen_enc`（生成编码器）和 `vision_gen_dec`（生成解码器）。基础 Janus 的生成路径是单向的（embedding → LLM → gen_head → VQ code），而 JanusFlow 的生成路径是双向的——需要一个编码器将带噪图像编码为 LLM 可理解的 embedding，以及一个解码器将 LLM 输出转换回像素空间的速度场。

### 模型组件的重新分工

```python
# 文件: janus/janusflow/models/modeling_vlm.py L132-169
class MultiModalityCausalLM(MultiModalityPreTrainedModel):
    def __init__(self, config: MultiModalityConfig):
        super().__init__(config)
        # 理解编码器：依然是 CLIP
        self.vision_und_enc_model = vision_und_enc_cls(**vision_und_enc_config.params)
        # 理解 aligner：简化为单层 Linear
        self.vision_und_enc_aligner = nn.Linear(1024, 2048, bias=True)
        # 理解起始 embedding
        self.beg_of_und_embed = nn.Parameter(torch.zeros(1, 2048))
        # 生成编码器：ShallowUViTEncoder
        self.vision_gen_enc_model = vision_gen_enc_cls(**vision_gen_enc_config.params)
        # 生成编码器 aligner
        self.vision_gen_enc_aligner = nn.Linear(768, 2048, bias=True)
        # 生成解码器：ShallowUViTDecoder
        self.vision_gen_dec_model = vision_gen_dec_cls(**vision_gen_dec_config.params)
        # 生成解码器 aligner（带 RMSNorm）
        self.vision_gen_dec_aligner_norm = LlamaRMSNorm(2048, eps=language_config.rms_norm_eps)
        self.vision_gen_dec_aligner = nn.Linear(2048, 768, bias=True)
```

与基础 Janus 相比，这里有几个关键变化：

**理解侧的 aligner 被简化**。基础版使用多层 MLP（`MlpProjector`），JanusFlow 直接使用单层 `nn.Linear(1024, 2048)`。这可能是因为 JanusFlow 在训练中发现简单线性投影已经足够，或者是为了减少参数以便将"预算"分配给更复杂的生成组件。

**生成解码器 aligner 增加了 RMSNorm**。从 LLM hidden state 到 UViT 解码器的转换路径上多了一层 `LlamaRMSNorm`。这是因为 LLM 输出的隐状态分布可能不稳定（尤其在训练初期），RMSNorm 能够将其归一化到一个稳定的范围，避免 UViT 解码器接收到异常值。

### beg_of_und_embed：理解起始标记

```python
# 文件: janus/janusflow/models/modeling_vlm.py L146
self.beg_of_und_embed = nn.Parameter(torch.zeros(1, 2048))
```

这是一个可学习的参数，在理解路径的 `prepare_inputs_embeds()` 中被拼接到图像 embedding 序列的开头：

```python
# 文件: janus/janusflow/models/modeling_vlm.py L199-206
beg_of_und_embed = self.beg_of_und_embed[0].detach().clone()
images_embeds = torch.cat(
    [
        beg_of_und_embed.view(1, 1, -1).repeat(images_embeds.shape[0], 1, 1),
        images_embeds,
    ],
    dim=1,
)
```

为什么需要这个额外的 embedding？在 JanusFlow 中，理解和生成的图像 embedding 都会进入同一个 LLM。这个"理解起始标记"充当了一种模态标识符，让 LLM 知道接下来的 embedding 来自理解编码器而非生成编码器。注意 `.detach().clone()` 的使用——这意味着在推理时该参数不参与梯度计算，但在训练时它是可以被更新的。

### 前向路径的差异

JanusFlow 的 `prepare_inputs_embeds()` 与基础版的逻辑框架相同，但在细节上有两处不同：

```python
# 文件: janus/janusflow/models/modeling_vlm.py L196-197
images_embeds = self.vision_und_enc_model(images)
images_embeds = self.vision_und_enc_aligner(images_embeds)
```

第一，视觉编码和 aligner 调用是分开的两步（基础版用 `self.aligner(self.vision_model(images))` 一行搞定）。第二，编码后立即拼接 `beg_of_und_embed`，使得每张图像的 token 数从 576 变为 577。

在生成路径上，差异更为显著。基础 Janus 的生成是 LLM 内部的自回归循环（逐 token 生成），而 JanusFlow 的生成是 LLM 外部的 ODE 求解循环（逐步去噪）。LLM 在每个 ODE 步骤中扮演的角色，不是预测下一个 token，而是将带噪图像的 embedding 转换为速度场的隐表示。

### 不再需要 VQ 组件

基础 Janus 的 `MultiModalityCausalLM` 包含 `gen_vision_model`（VQ 模型）、`gen_embed`（codebook embedding）和 `gen_head`（logits 输出头）。JanusFlow 完全移除了这些组件，取而代之的是 `vision_gen_enc_model`（ShallowUViTEncoder）和 `vision_gen_dec_model`（ShallowUViTDecoder）。

这一替换的意义是深远的：VQ tokenizer 引入了信息瓶颈——16384 个 codebook entry 能够表达的图像细节是有限的。Rectified flow 在连续空间操作，理论上可以生成任意精度的图像细节。代价是生成过程需要多步 ODE 求解（通常 30 步），而 VQ 方案是一步到位的离散解码。

### 设计权衡

JanusFlow 的架构更加对称：理解侧有编码器 + aligner，生成侧也有编码器 + aligner + 解码器 + aligner。这种对称性使得模型更容易理解和调试，但也意味着参数量增加。生成侧的 UViT 编码器/解码器虽然是"浅层"（Shallow）设计，仍然引入了可观的额外参数。

`beg_of_und_embed` 的设计体现了一种轻量级的模态区分策略。相比于为理解和生成使用完全不同的 attention mask 或 position encoding，一个额外的标记 embedding 更加简洁。但这也意味着 LLM 需要从单个 token 中学会区分两种视觉模态——这对训练数据的质量和数量提出了更高要求。

### 本章小结

JanusFlow 用 rectified flow 替代了 VQ 离散化，带来了架构层面的显著变化：配置从五组（vision/aligner/gen_vision/gen_aligner/gen_head）变为三组（und_enc/gen_enc/gen_dec），增加了 `beg_of_und_embed` 作为模态标识，生成侧引入了 ShallowUViT 编码器/解码器对，并用 RMSNorm 稳定 LLM 到解码器的映射。这些变化共同支撑了从"自回归离散生成"到"ODE 连续生成"的范式转换。
