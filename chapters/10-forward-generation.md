## 第十章：生成前向传播

> 如果说理解路径是"从图像到文字"，那么生成路径就是"从文字到图像"。Janus 的图像生成并不使用扩散模型，而是将其建模为自回归序列预测——逐个生成 576 个离散图像 token，再通过 VQ 解码器还原为像素。这一章深入分析生成推理的完整流程，包括 Classifier-Free Guidance（CFG）的巧妙实现。

### 生成推理的整体架构

生成推理定义在 `generation_inference.py` 中。与理解路径不同，生成不使用 `prepare_inputs_embeds()`，而是直接操作 LLM 的 embedding 层和自定义的 `gen_head`。

```python
# 文件: generation_inference.py L55-65
@torch.inference_mode()
def generate(
    mmgpt: MultiModalityCausalLM,
    vl_chat_processor: VLChatProcessor,
    prompt: str,
    temperature: float = 1,
    parallel_size: int = 16,
    cfg_weight: float = 5,
    image_token_num_per_image: int = 576,
    img_size: int = 384,
    patch_size: int = 16,
):
```

`parallel_size=16` 意味着同时生成 16 张候选图像。这不是为了 batch 效率，而是从多个采样结果中挑选最优的——在实际应用中用户通常会选择效果最好的一张。

### CFG 的 batch 构造

Classifier-Free Guidance 是控制生成质量的关键技术。它的核心思想是：同时计算有条件（conditional）和无条件（unconditional）的预测，然后用加权差值来增强条件信号。

```python
# 文件: generation_inference.py L69-74
tokens = torch.zeros((parallel_size*2, len(input_ids)), dtype=torch.int).cuda()
for i in range(parallel_size*2):
    tokens[i, :] = input_ids
    if i % 2 != 0:
        tokens[i, 1:-1] = vl_chat_processor.pad_id
```

这段代码的设计非常巧妙：创建 `parallel_size*2` 个序列，偶数行保留完整的 prompt（有条件），奇数行将中间内容替换为 pad token（无条件）。注意只保留了首尾 token（`tokens[i, 1:-1]` 被替换），这是因为首 token（BOS）和末尾的 `<begin_of_image>` 标记仍然需要保留，让模型知道"现在该生成图像了"。

为什么不单独跑两遍（一遍 conditional，一遍 unconditional）？因为将 cond 和 uncond 交错放在同一个 batch 中，可以共享 KV cache 的内存分配和一次 forward pass 的计算，效率更高。

### 自回归生成循环

```python
# 文件: generation_inference.py L79-95
for i in range(image_token_num_per_image):
    outputs = mmgpt.language_model.model(
        inputs_embeds=inputs_embeds, use_cache=True,
        past_key_values=outputs.past_key_values if i != 0 else None
    )
    hidden_states = outputs.last_hidden_state

    logits = mmgpt.gen_head(hidden_states[:, -1, :])
    logit_cond = logits[0::2, :]
    logit_uncond = logits[1::2, :]

    logits = logit_uncond + cfg_weight * (logit_cond - logit_uncond)
    probs = torch.softmax(logits / temperature, dim=-1)

    next_token = torch.multinomial(probs, num_samples=1)
    generated_tokens[:, i] = next_token.squeeze(dim=-1)
```

循环体中的关键步骤：

1. **LLM forward**：注意这里调用的是 `language_model.model` 而不是 `language_model`，即 LlamaModel 而非 LlamaForCausalLM。这是因为我们不需要文本 LM head，而是要用自定义的 `gen_head` 来预测图像 token。

2. **CFG 加权**：通过 `logits[0::2]` 和 `logits[1::2]` 分别提取 conditional 和 unconditional 的 logits。公式 `logit_uncond + cfg_weight * (logit_cond - logit_uncond)` 等价于在 unconditional 基础上，按 `cfg_weight` 倍放大条件信号的贡献。`cfg_weight=5` 表示条件引导信号被放大了 5 倍。

3. **采样**：使用 temperature 控制随机性后，通过 `multinomial` 采样得到下一个 token。

### token 回馈机制

```python
# 文件: generation_inference.py L93-95
next_token = torch.cat(
    [next_token.unsqueeze(dim=1), next_token.unsqueeze(dim=1)], dim=1
).view(-1)
img_embeds = mmgpt.prepare_gen_img_embeds(next_token)
inputs_embeds = img_embeds.unsqueeze(dim=1)
```

生成的 token 需要回馈给模型作为下一步的输入。这里将同一个 token 复制两份（分别给 cond 和 uncond 路径），通过 `prepare_gen_img_embeds()` 转换为 embedding。`unsqueeze(dim=1)` 使其成为长度为 1 的序列，配合 KV cache 实现增量解码。

注意 cond 和 uncond 路径使用**相同的生成 token**——CFG 只影响 logits 层面的概率分布，不会让两条路径生成不同的 token。这保证了 KV cache 的一致性。

### VQ 解码：从 token 到像素

```python
# 文件: generation_inference.py L98-104
dec = mmgpt.gen_vision_model.decode_code(
    generated_tokens.to(dtype=torch.int),
    shape=[parallel_size, 8, img_size//patch_size, img_size//patch_size]
)
dec = dec.to(torch.float32).cpu().numpy().transpose(0, 2, 3, 1)
dec = np.clip((dec + 1) / 2 * 255, 0, 255)
```

576 个 token 生成完毕后，调用 VQ 模型的 `decode_code()` 方法将其还原为图像。`shape` 参数中的 `8` 是 codebook 的 embedding 维度，`img_size//patch_size = 384//16 = 24` 是空间分辨率。也就是说，576 个 token 被重排为 24x24 的 2D 网格，每个位置对应一个 8 维的 VQ code，最终解码为 384x384 的 RGB 图像。

像素值的后处理 `(dec + 1) / 2 * 255` 说明模型输出的范围是 [-1, 1]，这是图像生成领域的常见归一化方式。

### 设计权衡

自回归图像生成的一个固有局限是**串行性**：576 个 token 必须逐个生成，无法并行。这使得生成速度远慢于单步或少步扩散模型。Janus 通过 KV cache 优化了单步计算量，但总步数无法减少。

CFG 的 batch 交错设计（而非两次独立 forward）是一个工程上的明智选择，将显存开销从"两倍模型"降低到"两倍 batch"。但 `parallel_size*2` 的 batch 大小也意味着显存需求随并行生成数线性增长，在资源受限时需要权衡。

另一个值得注意的设计是直接在 logits 空间做 CFG，而非在 embedding 或像素空间。这保证了采样过程只需要一次 softmax 操作，实现简洁。但 logits 空间的 CFG 效果是否最优，学术界仍有讨论。

### 本章小结

Janus 的图像生成是一个自回归过程：LLM 逐步预测 576 个离散图像 token，每一步通过 `gen_head` 产生 logits，经 CFG 加权和 temperature 采样后确定 token，再通过 `gen_embed + gen_aligner` 转换为下一步的输入 embedding。生成完成后，VQ 解码器将离散 token 序列还原为 384x384 的 RGB 图像。整个过程复用了 LLM 的自回归框架，没有引入任何扩散模型组件，体现了 Janus "统一架构"的设计理念。
