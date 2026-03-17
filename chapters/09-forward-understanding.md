## 第九章：理解前向传播

> 当图像像素和文本 token 在处理器中完成各自的编码后，它们需要在同一个向量空间中"汇合"。`prepare_inputs_embeds()` 就是实现这一融合的关键函数——它将视觉编码器的输出精准地嵌入到语言模型的 embedding 序列中，让 Transformer 能够同时"看到"图像和文字。

### 整体数据流

理解前向传播的数据流可以概括为一条链路：

```
pixel_values → vision_model → aligner → images_embeds
input_ids → language_embedding → inputs_embeds
images_embeds + inputs_embeds → 融合后的 inputs_embeds → LLM
```

这条链路的核心逻辑集中在 `MultiModalityCausalLM.prepare_inputs_embeds()` 方法中。

### prepare_inputs_embeds() 详解

```python
# 文件: janus/models/modeling_vlm.py L221-260
def prepare_inputs_embeds(
    self,
    input_ids: torch.LongTensor,       # [b, T]
    pixel_values: torch.FloatTensor,    # [b, n_images, 3, h, w]
    images_seq_mask: torch.LongTensor,  # [b, T]
    images_emb_mask: torch.LongTensor,  # [b, n_images, n_image_tokens]
    **kwargs,
):
```

函数接收四个核心输入，每个都来自上一章介绍的 `BatchedVLChatProcessorOutput`。让我们逐步拆解算法。

### 第一步：视觉编码

```python
# 文件: janus/models/modeling_vlm.py L243-246
bs, n = pixel_values.shape[0:2]
images = rearrange(pixel_values, "b n c h w -> (b n) c h w")
images_embeds = self.aligner(self.vision_model(images))
```

首先用 `einops.rearrange` 将 `[batch, n_images, 3, h, w]` 展平为 `[batch*n_images, 3, h, w]`，这样就能一次性通过视觉编码器处理所有图像。`vision_model`（SigLIP/CLIP）输出 `[batch*n_images, 576, 1024]` 的特征序列，再经过 `aligner`（MLP 投影器）映射到语言模型的维度空间 `[batch*n_images, 576, D]`。

这里的设计哲学是"先批量编码，再按需重排"。将所有图像拼成一个大 batch 处理，比逐张编码效率高得多，尤其在多图对话场景下。

### 第二步：维度重排与掩码展平

```python
# 文件: janus/models/modeling_vlm.py L248-251
images_embeds = rearrange(images_embeds, "(b n) t d -> b (n t) d", b=bs, n=n)
images_emb_mask = rearrange(images_emb_mask, "b n t -> b (n t)")
```

编码完成后，将 `[batch*n_images, T2, D]` 重新组织为 `[batch, n_images*T2, D]`。同时将 `images_emb_mask` 从三维 `[batch, n_images, n_tokens]` 展平为二维 `[batch, n_images*n_tokens]`。

这一步的目的是将多张图像的 embedding 在 token 维度上连接起来。如果一条数据包含两张图像，每张 576 个 token，那么展平后就是一个长度为 1152 的 embedding 序列。掩码也相应展平，保持与 embedding 的一一对应。

### 第三步：文本 embedding 获取

```python
# 文件: janus/models/modeling_vlm.py L254-255
input_ids[input_ids < 0] = 0  # ignore the image embeddings
inputs_embeds = self.language_model.get_input_embeddings()(input_ids)
```

这里有一个重要的安全处理：将负数 ID 置零。在某些情况下，特殊 token 的 ID 可能为负值（例如被标记为忽略的位置），直接查 embedding 表会越界。置零后这些位置会获得一个临时的 embedding，但不用担心——它们马上会被图像 embedding 覆盖。

### 第四步：embedding 替换（核心操作）

```python
# 文件: janus/models/modeling_vlm.py L257-258
inputs_embeds[images_seq_mask] = images_embeds[images_emb_mask]
```

这一行代码是整个融合过程的精髓。它利用布尔索引的广播机制，将 `inputs_embeds` 中标记为图像位置的 embedding（由 `images_seq_mask` 指定）替换为视觉编码器输出的对应 embedding（由 `images_emb_mask` 筛选）。

这个操作能够正确工作，依赖于一个关键不变量：`torch.sum(images_seq_mask) == torch.sum(images_emb_mask)`。也就是说，序列中图像 token 的总数必须与有效图像 embedding 的总数严格相等。这个不变量由上一章的 `add_image_token()` 和 `batchify()` 共同保证。

### vision_head：生成路径的输出头

在理解路径之外，模型还有一个用于图像生成的输出头 `vision_head`：

```python
# 文件: janus/models/modeling_vlm.py L36-51
class vision_head(torch.nn.Module):
    def __init__(self, params):
        super().__init__()
        self.output_mlp_projector = torch.nn.Linear(
            params.n_embed, params.image_token_embed
        )
        self.vision_activation = torch.nn.GELU()
        self.vision_head = torch.nn.Linear(
            params.image_token_embed, params.image_token_size
        )
```

这是一个两层 MLP，从语言模型的隐藏状态映射到 VQ codebook 的大小（默认 16384）。它在生成任务中负责预测下一个图像 token 的概率分布，与文本生成中的 LM head 角色类似。

### prepare_gen_img_embeds：生成侧的 embedding

```python
# 文件: janus/models/modeling_vlm.py L262-263
def prepare_gen_img_embeds(self, image_ids: torch.LongTensor):
    return self.gen_aligner(self.gen_embed(image_ids))
```

生成路径使用独立的 `gen_embed`（一个 Embedding 层，将 VQ code 映射到低维空间）和 `gen_aligner`（MLP 投影到语言模型维度）。这体现了 Janus 的核心设计理念：理解和生成使用**解耦的视觉编码器**。理解侧用 SigLIP 从连续图像中提取语义特征，生成侧用 VQ codebook 建立离散 token 空间。两者通过不同的 aligner 映射到共享的语言模型维度。

### 设计权衡与局限

embedding 替换操作的优雅之处在于它完全依赖掩码索引，不需要知道图像在序列中的具体位置。但这也带来一个隐含要求：掩码中 True 的数量和顺序必须严格匹配。如果处理器和模型之间的约定出现偏差（例如 `num_image_tokens` 配置不一致），错误会在此处以难以调试的方式暴露。

另一个值得注意的权衡是，`aligner` 的设计非常简洁（一个 MLP），这意味着视觉特征到语言空间的映射能力有限。更复杂的映射（如 cross-attention）可能带来更好的对齐效果，但也会增加参数量和训练难度。Janus 选择简单 MLP 的策略与 LLaVA 系列一致，经验证明这种简单方案在大规模训练下已足够有效。

### 本章小结

`prepare_inputs_embeds()` 是 Janus 理解路径的核心函数，它通过四个步骤完成图文融合：批量视觉编码、维度重排、文本 embedding 获取、掩码索引替换。整个过程的正确性由 `images_seq_mask` 和 `images_emb_mask` 的数量一致性保证。理解侧和生成侧使用解耦的视觉编码器（SigLIP vs VQ）和独立的 aligner，但共享同一个 LLM backbone——这正是 Janus "统一架构，解耦编码"的精髓所在。
