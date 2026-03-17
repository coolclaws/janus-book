# 第七章 语言模型集成

> LLaMA 语言模型是 Janus 架构的"大脑"，它接收来自理解侧和生成侧的视觉 token，与文本 token 统一处理，完成推理和生成任务。本章将分析 LLaMA 骨干的集成方式、统一 token 嵌入的设计，以及 vision_head 如何将 LLM 的隐藏状态映射为图像生成的离散 token。

## LLaMA 骨干的集成

Janus 直接复用了 HuggingFace Transformers 库中的 `LlamaForCausalLM`：

```
# 文件: janus/models/modeling_vlm.py L218-219
language_config = config.language_config
self.language_model = LlamaForCausalLM(language_config)
```

这是一个务实的工程选择。Janus 没有魔改 LLaMA 的内部结构（如注意力机制或 FFN 层），而是将其作为黑盒使用。所有的多模态扩展都发生在 LLaMA 的"外围"——输入侧通过嵌入替换注入视觉信息，输出侧通过额外的 head 提取图像生成 logits。

配置通过 `MultiModalityConfig` 中的 `language_config` 字段传入，类型为 `LlamaConfig`：

```
# 文件: janus/models/modeling_vlm.py L176-180
language_config = kwargs.get("language_config", {})
if isinstance(language_config, LlamaConfig):
    self.language_config = language_config
else:
    self.language_config = LlamaConfig(**language_config)
```

这段代码同时兼容了已实例化的 `LlamaConfig` 对象和原始字典两种输入格式，提高了配置加载的鲁棒性。

## 统一 token 嵌入

Janus 的核心设计思想是让视觉 token 和文本 token 在同一个嵌入空间中被 LLaMA 统一处理。理解侧的实现在 `prepare_inputs_embeds` 中：

```
# 文件: janus/models/modeling_vlm.py L253-258
input_ids[input_ids < 0] = 0
inputs_embeds = self.language_model.get_input_embeddings()(input_ids)
inputs_embeds[images_seq_mask] = images_embeds[images_emb_mask]
return inputs_embeds
```

这三行代码实现了一个精巧的"嵌入替换"机制。首先，所有 token（包括图像占位符）都通过 LLaMA 的文本嵌入层得到初始嵌入。然后，图像占位符位置的嵌入被视觉编码器的输出替换。这样，LLaMA 看到的是一个混合序列：文本位置保持原始嵌入，图像位置被替换为经过 Aligner 投影后的视觉特征。

`images_seq_mask` 是一个布尔掩码，标记输入序列中哪些位置属于图像 token。负数 ID 先被清零（`input_ids[input_ids < 0] = 0`）是为了避免嵌入层索引越界——这些位置的初始嵌入无论是什么，都会被立即替换。

生成侧的嵌入注入更直接：

```
# 文件: janus/models/modeling_vlm.py L214-216
self.gen_embed = torch.nn.Embedding(
    gen_vision_config.params.image_token_size,
    gen_vision_config.params.n_embed
)
```

`gen_embed` 是一个独立于 LLaMA 文本嵌入的 Embedding 层。`image_token_size` 等于 codebook 大小（16384），`n_embed` 等于 LLM 嵌入维度。每个离散图像 token ID 通过这个 Embedding 层映射为向量，再经 `gen_aligner` 投影后，以与文本嵌入完全相同的维度送入 LLaMA。

这里有一个设计细节：`gen_embed` 的词汇表大小（16384）与 LLaMA 文本词汇表大小（如 32000）是独立的。Janus 没有扩展 LLaMA 的原始词汇表来容纳图像 token，而是在 LLaMA 外部维护了一套独立的图像 token 嵌入。这避免了修改预训练权重的复杂性。

## vision_head：从隐藏状态到图像 token

vision_head 是生成侧的"翻译官"，负责将 LLaMA 的隐藏状态转换为 VQ codebook 上的概率分布：

```
# 文件: janus/models/modeling_vlm.py L36-51
class vision_head(torch.nn.Module):
    def __init__(self, params):
        super().__init__()
        self.output_mlp_projector = torch.nn.Linear(
            params.n_embed, params.image_token_embed)
        self.vision_activation = torch.nn.GELU()
        self.vision_head = torch.nn.Linear(
            params.image_token_embed, params.image_token_size)

    def forward(self, x):
        x = self.output_mlp_projector(x)
        x = self.vision_activation(x)
        x = self.vision_head(x)
        return x
```

结构为三层：`Linear(n_embed → image_token_embed) → GELU → Linear(image_token_embed → image_token_size)`。其中 `n_embed` 是 LLM 隐藏维度（如 2048），`image_token_embed` 是中间维度，`image_token_size` 是 codebook 大小（16384）。输出的 logits 经 softmax 后就是每个 codebook 条目的预测概率。

这个三层结构与 LLM 的 `lm_head`（通常是单层 Linear）相比多了一层非线性变换。原因在于图像 token 的预测任务比文本 token 更困难——16384 个视觉 token 之间的语义关系远不如文本词汇表那样有结构化的先验，额外的非线性层有助于建模这种复杂的映射。

## 生成时的自回归循环

将所有组件串联起来，图像生成的自回归循环如下（参考 README 中的生成代码）：

```
# 推理伪代码，综合 README.md 示例
for i in range(image_token_num_per_image):    # 576 步
    outputs = mmgpt.language_model.model(inputs_embeds=inputs_embeds, ...)
    hidden_states = outputs.last_hidden_state
    # vision_head 将隐藏状态映射为 codebook logits
    logits = mmgpt.gen_head(hidden_states[:, -1, :])
    # Classifier-Free Guidance
    logit_cond = logits[0::2, :]
    logit_uncond = logits[1::2, :]
    logits = logit_uncond + cfg_weight * (logit_cond - logit_uncond)
    # 采样下一个图像 token
    next_token = torch.multinomial(torch.softmax(logits / temperature, dim=-1), num_samples=1)
    # 将 token 转为嵌入，作为下一步输入
    img_embeds = mmgpt.prepare_gen_img_embeds(next_token)
    inputs_embeds = img_embeds.unsqueeze(dim=1)
```

每一步中，`gen_head`（即 `vision_head` 实例）将 LLM 最后一个位置的隐藏状态映射为 16384 维 logits。Classifier-Free Guidance（CFG）通过同时运行有条件和无条件生成，增强了文本指令对图像内容的控制力。采样得到的 token ID 通过 `prepare_gen_img_embeds`（即 `gen_embed → gen_aligner`）转为嵌入，送入下一步。

576 步循环完成后，所有 token ID 送入 `gen_vision_model.decode_code()` 恢复为像素图像。

## Config 注册机制

```
# 文件: janus/models/modeling_vlm.py L266-272
AutoConfig.register("vision", VisionConfig)
AutoConfig.register("aligner", AlignerConfig)
AutoConfig.register("gen_vision", GenVisionConfig)
AutoConfig.register("gen_aligner", GenAlignerConfig)
AutoConfig.register("gen_head", GenHeadConfig)
AutoConfig.register("multi_modality", MultiModalityConfig)
AutoModelForCausalLM.register(MultiModalityConfig, MultiModalityCausalLM)
```

这段模块级注册代码使得 `AutoModelForCausalLM.from_pretrained("deepseek-ai/Janus-Pro-7B")` 能够自动识别并加载 Janus 模型。每个子组件的配置（视觉、对齐器、生成等）都注册为独立的 config 类型，保持了 HuggingFace 生态的规范性。

## 设计权衡

将 LLaMA 作为黑盒使用的好处是可以直接复用预训练权重和 HuggingFace 工具链，降低了工程复杂度。代价是无法对 LLaMA 的内部机制做多模态特化的优化，例如在注意力层中区分视觉 token 和文本 token。

`gen_embed` 与 LLaMA 文本嵌入相互独立，这简化了训练（可以冻结 LLaMA 嵌入层），但也意味着图像 token 和文本 token 的嵌入空间没有显式对齐，对齐的责任完全落在 `gen_aligner` 上。

## 本章小结

Janus 通过三种机制实现了 LLaMA 的多模态扩展：嵌入替换将视觉特征注入输入序列，独立的 `gen_embed` 为图像 token 提供嵌入，`vision_head` 将隐藏状态映射为 codebook logits。LLaMA 本身不做任何修改，所有多模态能力都通过外围模块实现。这种非侵入式的集成方式，使得 Janus 可以无缝跟进 LLaMA 的版本升级，同时保持多模态功能的稳定性。
