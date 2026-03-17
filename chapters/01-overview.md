# 第一章 项目概览

> Janus 是 DeepSeek 推出的统一多模态理解与生成框架。它以罗马双面神 Janus 命名，寓意模型同时拥有"看懂图像"和"生成图像"两张面孔。本章将带你从宏观视角认识 Janus 项目的核心目标、三代演进路线，以及它最关键的设计创新——视觉编码解耦。

## Janus 要解决什么问题

在多模态大模型领域，"理解"和"生成"长期被视为两条独立的技术路线。理解侧模型（如 LLaVA）需要高层语义特征来回答关于图像的问题；生成侧模型（如 DALL-E）则需要低层像素级特征来重建图像细节。传统做法是为每个任务训练专门的模型，或者强行用同一个视觉编码器同时服务两种任务——后者往往导致性能互相拖累。

Janus 的核心主张是：**理解和生成可以在同一个自回归 Transformer 中统一完成，前提是将视觉编码解耦为两条独立通路**。这个看似简单的设计选择，消除了两种任务对视觉表示的冲突需求。

## 三代演进

### Janus（第一代，2024 年 10 月）

第一代 Janus 验证了"解耦视觉编码 + 统一 Transformer"的可行性。理解侧使用 SigLIP ViT 提取语义特征，生成侧使用 VQ 分词器将图像离散化为 token 序列。两种视觉表示通过各自的 Aligner 投影到 LLM 的嵌入空间，由同一个 LLaMA 骨干网络统一处理。

### JanusFlow（第二代，2024 年 11 月）

JanusFlow 将生成侧从离散 VQ 分词替换为 rectified flow——一种连续域的生成方法。这一改动提升了图像生成质量，同时证明了 Janus 解耦架构的灵活性：生成侧的编码方式可以独立替换，不影响理解侧。

### Janus-Pro（第三代，2025 年 1 月）

Janus-Pro 在第一代架构基础上进行了三方面增强：优化训练策略、扩大训练数据规模、以及将模型尺寸从 1.3B 扩展到 7B。它在多模态理解和文生图两个方向上都取得了显著的性能提升。

## 核心创新：解耦视觉编码

Janus 最核心的设计可以在主模型类 `MultiModalityCausalLM` 中清晰看到：

```
# 文件: janus/models/modeling_vlm.py L190-219
class MultiModalityCausalLM(MultiModalityPreTrainedModel):
    def __init__(self, config: MultiModalityConfig):
        super().__init__(config)
        # 理解侧：SigLIP ViT + Aligner
        self.vision_model = vision_cls(**vision_config.params)
        self.aligner = aligner_cls(aligner_config.params)
        # 生成侧：VQ Model + Gen Aligner + Gen Head
        self.gen_vision_model = gen_vision_cls()
        self.gen_aligner = gen_aligner_cls(gen_aligner_config.params)
        self.gen_head = gen_head_cls(gen_head_config.params)
        self.gen_embed = torch.nn.Embedding(...)
        # 统一语言模型
        self.language_model = LlamaForCausalLM(language_config)
```

这段代码揭示了 Janus 的核心架构：`vision_model` 和 `gen_vision_model` 是完全独立的两套视觉系统，但它们共享同一个 `language_model`。理解侧通过 `aligner` 投影特征，生成侧通过 `gen_aligner` 和 `gen_embed` 投影 token 嵌入。

这种设计的深层原因在于：理解任务需要**高维语义表示**（SigLIP 输出 1024 维），而生成任务需要**低维离散编码**（VQ codebook 仅 8 维）。强制共享编码器意味着一个编码器必须同时优化这两个相互矛盾的目标。解耦后，每个编码器可以专注于自己的任务，而语言模型作为统一的"思考中枢"来协调两者。

## 设计权衡与局限

解耦架构带来灵活性的同时，也引入了额外的参数开销——模型需要维护两套视觉编码器。不过，相比让单一编码器在两种任务间妥协所导致的性能损失，这种参数增长是值得的。此外，理解侧和生成侧缺乏特征层面的直接交互，这限制了模型在需要同时理解和生成的复合任务上的能力。

## 本章小结

Janus 通过"视觉编码解耦 + 统一 Transformer"的架构设计，在一个模型中同时实现了多模态理解和图像生成。三代演进逐步验证了架构的有效性、灵活性和可扩展性。理解其核心代码结构——特别是 `MultiModalityCausalLM` 中理解侧与生成侧的分离——是深入分析后续模块的基础。
