# 第五章 投影与对齐

> 视觉编码器输出的特征维度通常与语言模型的嵌入维度不一致。投影器（Projector）的职责就是桥接这个维度鸿沟，将视觉表示"翻译"为语言模型能够理解的格式。本章将深入分析 Janus 中 MlpProjector 的四种投影策略及其设计考量。

## 为什么需要对齐层

SigLIP ViT 输出的特征维度为 1024（`siglip_large` 配置）或 1152（`so400m` 配置），而 LLaMA 语言模型的嵌入维度通常为 2048（1.3B 模型）或 4096（7B 模型）。更重要的是，视觉特征和语言嵌入处于不同的表示空间——即使维度相同，它们的语义也不对齐。

MlpProjector 的作用不仅是维度映射，更是**语义空间的对齐**。它学习将视觉特征从"图像理解空间"转换到"语言模型空间"，使得 LLM 能够像处理文本 token 一样自然地处理视觉 token。

## 四种投影策略

MlpProjector 通过 `projector_type` 配置参数支持四种策略，复杂度逐步递增：

### identity：恒等映射

```
# 文件: janus/models/projector.py L33-34
if cfg.projector_type == "identity":
    modules = nn.Identity()
```

最简单的策略——不做任何变换。这要求视觉编码器的输出维度与 LLM 嵌入维度完全一致。主要用于消融实验中作为 baseline，验证投影层本身的贡献。

### linear：线性投影

```
# 文件: janus/models/projector.py L36-37
elif cfg.projector_type == "linear":
    modules = nn.Linear(cfg.input_dim, cfg.n_embed)
```

单层线性变换，将 `input_dim` 映射到 `n_embed`。这是最基本的维度转换，但缺少非线性变换能力，难以处理视觉与语言空间之间的复杂映射关系。在 LLaVA 的早期版本中，线性投影被证明是一个有效但非最优的选择。

### mlp_gelu：多层感知机

```
# 文件: janus/models/projector.py L39-45
elif cfg.projector_type == "mlp_gelu":
    mlp_depth = cfg.get("depth", 1)
    modules = [nn.Linear(cfg.input_dim, cfg.n_embed)]
    for _ in range(1, mlp_depth):
        modules.append(nn.GELU())
        modules.append(nn.Linear(cfg.n_embed, cfg.n_embed))
    modules = nn.Sequential(*modules)
```

这是 Janus 理解侧和生成侧对齐器的默认策略。结构为 `Linear → [GELU → Linear] × (depth-1)`。注意第一层负责维度转换（`input_dim → n_embed`），后续层在 `n_embed` 维度上做非线性精炼。

`depth` 参数通过 `cfg.get("depth", 1)` 获取，默认值为 1 意味着退化为单层线性。Janus 实际使用 `depth=2`（可从配置推断），即 `Linear(1024, 2048) → GELU → Linear(2048, 2048)` 的两层结构。

选择 GELU 而非 ReLU 作为激活函数是因为：GELU 在零点附近是平滑的，避免了 ReLU 的"神经元死亡"问题，与 Transformer 家族中的惯例保持一致。

### low_high_hybrid_split_mlp_gelu：高低分辨率混合

```
# 文件: janus/models/projector.py L47-56
elif cfg.projector_type == "low_high_hybrid_split_mlp_gelu":
    mlp_depth = cfg.get("depth", 1)
    self.high_up_proj = nn.Linear(cfg.input_dim, cfg.n_embed // 2)
    self.low_up_proj = nn.Linear(cfg.input_dim, cfg.n_embed // 2)
    modules = []
    for _ in range(1, mlp_depth):
        modules.append(nn.GELU())
        modules.append(nn.Linear(cfg.n_embed, cfg.n_embed))
    modules = nn.Sequential(*modules)
```

这是最复杂的策略，设计用于混合分辨率的视觉编码器场景。它接收一个 tuple 输入 `(high_res_x, low_res_x)`，分别通过独立的线性层投影到 `n_embed // 2` 维，然后拼接为 `n_embed` 维，再经过后续的 GELU + Linear 层精炼。

## forward 方法的分支处理

```
# 文件: janus/models/projector.py L63-86
def forward(self, x_or_tuple):
    if isinstance(x_or_tuple, tuple):
        high_x, low_x = x_or_tuple
        high_x = self.high_up_proj(high_x)
        low_x = self.low_up_proj(low_x)
        x = torch.concat([high_x, low_x], dim=-1)
    else:
        x = x_or_tuple
    return self.layers(x)
```

forward 方法通过 `isinstance` 检查输入类型来自动选择处理路径。当输入是 tuple 时走 hybrid 路径，否则直接传给 `self.layers`。这种设计使得 MlpProjector 的接口统一——调用方不需要关心内部使用的是哪种策略。

值得注意的是，hybrid 策略将高分辨率和低分辨率特征投影到**各占一半**的维度，然后拼接。这隐含了一个假设：高分辨率和低分辨率特征对最终表示同等重要。如果实际场景中某一方信息量更大，这种均等分配可能不是最优的。

## 在 Janus 中的使用方式

在 `MultiModalityCausalLM` 中，投影器出现在两个位置：

**理解侧对齐**（`self.aligner`）：将 SigLIP 输出从 1024 维投影到 LLM 的 2048 维。在 `prepare_inputs_embeds` 中被调用：

```
# 文件: janus/models/modeling_vlm.py L246
images_embeds = self.aligner(self.vision_model(images))
```

**生成侧对齐**（`self.gen_aligner`）：将 `gen_embed` 的输出投影到 LLM 嵌入空间。在 `prepare_gen_img_embeds` 中被调用：

```
# 文件: janus/models/modeling_vlm.py L262-263
def prepare_gen_img_embeds(self, image_ids):
    return self.gen_aligner(self.gen_embed(image_ids))
```

两处都使用 `MlpProjector`，但配置不同：理解侧的 `input_dim` 来自 SigLIP 的输出维度，生成侧的 `input_dim` 来自 VQ codebook 的嵌入维度。

## 设计权衡

Janus 选择了相对轻量的 MLP 投影器，而非更复杂的交叉注意力对齐（如 Flamingo 的 Perceiver Resampler）。MLP 投影器保持了每个视觉 token 的独立性——576 个 patch token 在投影后仍然是 576 个 token，没有信息压缩或融合。这保留了空间信息，但也意味着 LLM 需要处理较长的视觉 token 序列，增加了推理时的计算成本。

另一个权衡是投影器的深度。更深的投影器有更强的非线性建模能力，但也更容易过拟合，且增加了理解侧的延迟。Janus 选择 depth=2 是一个平衡点。

## 本章小结

MlpProjector 提供了四种从简到繁的投影策略，满足不同场景的需求。核心的 `mlp_gelu` 策略通过 `Linear → GELU → Linear` 结构完成维度转换和语义空间对齐。`low_high_hybrid_split_mlp_gelu` 策略则为混合分辨率编码器提供了分通道投影再融合的方案。投影器虽然参数量小，但它是连接视觉世界和语言世界的关键桥梁。
