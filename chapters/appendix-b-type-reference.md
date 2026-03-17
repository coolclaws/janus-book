# 附录 B：核心类型速查

本附录汇总了 Janus 项目中所有关键类和类型，按模块分组整理。每个条目包含类名、所在文件路径、用途说明，以及核心属性和方法。

---

## 1. 顶层模型

### MultiModalityCausalLM

| 项目 | 内容 |
|------|------|
| **文件** | `janus/models/modeling_vlm.py` |
| **父类** | `MultiModalityPreTrainedModel` → `PreTrainedModel` |
| **用途** | Janus 的顶层模型类，统一封装理解侧和生成侧的所有子模块，是推理和训练的入口 |

**核心属性：**

| 属性 | 类型 | 说明 |
|------|------|------|
| `vision_model` | `CLIPVisionTower` | 理解侧视觉编码器 |
| `aligner` | `MlpProjector` | 理解侧模态对齐投影层 |
| `gen_vision_model` | `VQModel` | 生成侧视觉 tokenizer（VQ-VAE） |
| `gen_aligner` | `MlpProjector` | 生成侧模态对齐投影层 |
| `gen_head` | `vision_head` | 生成侧预测头，输出图像 token 的 logits |
| `gen_embed` | `nn.Embedding` | 生成侧图像 token 的 embedding 层 |
| `language_model` | `LlamaForCausalLM` | 语言模型主干 |

**核心方法：**

| 方法 | 签名 | 说明 |
|------|------|------|
| `prepare_inputs_embeds` | `(input_ids, pixel_values, images_seq_mask, images_emb_mask) → Tensor` | 将图像 embedding 注入文本 embedding 序列，用于理解侧推理 |
| `prepare_gen_img_embeds` | `(image_ids) → Tensor` | 将离散图像 token ID 转换为连续 embedding，用于生成侧自回归过程 |

---

### MultiModalityConfig

| 项目 | 内容 |
|------|------|
| **文件** | `janus/models/modeling_vlm.py` |
| **父类** | `PretrainedConfig` |
| **用途** | Janus 模型的顶层配置类，聚合所有子模块的配置 |

**核心属性：**

| 属性 | 类型 | 说明 |
|------|------|------|
| `vision_config` | `VisionConfig` | 理解侧视觉编码器配置 |
| `aligner_config` | `AlignerConfig` | 理解侧对齐层配置 |
| `gen_vision_config` | `GenVisionConfig` | 生成侧视觉 tokenizer 配置 |
| `gen_aligner_config` | `GenAlignerConfig` | 生成侧对齐层配置 |
| `gen_head_config` | `GenHeadConfig` | 生成侧预测头配置 |
| `language_config` | `LlamaConfig` | 语言模型配置 |

---

### vision_head

| 项目 | 内容 |
|------|------|
| **文件** | `janus/models/modeling_vlm.py` |
| **父类** | `torch.nn.Module` |
| **用途** | 生成侧的输出头，将 LLM 隐藏状态映射为图像 token 的概率分布 |

**核心属性：**

| 属性 | 类型 | 说明 |
|------|------|------|
| `output_mlp_projector` | `nn.Linear` | 第一层线性投影，从 `n_embed` 映射到 `image_token_embed` |
| `vision_activation` | `nn.GELU` | GELU 激活函数 |
| `vision_head` | `nn.Linear` | 第二层线性投影，从 `image_token_embed` 映射到 `image_token_size`（码本大小） |

**前向流程：** `x → Linear → GELU → Linear → logits`

---

## 2. 视觉编码器

### CLIPVisionTower

| 项目 | 内容 |
|------|------|
| **文件** | `janus/models/clip_encoder.py` |
| **父类** | `nn.Module` |
| **用途** | 理解侧的视觉编码器封装层，内部使用 SigLIP ViT 提取图像特征 |

**核心属性：**

| 属性 | 类型 | 说明 |
|------|------|------|
| `model_name` | `str` | 模型名称，如 `"siglip_large_patch16_384"` |
| `select_feature` | `str` | 特征选择模式——`"patch"`（去掉 CLS token）、`"cls_patch"` 或 `"same"` |
| `select_layer` | `int` | 选择第几层的输出，默认 `-2`（倒数第二层） |
| `vision_tower` | `VisionTransformer` | 内部 ViT 实例 |
| `image_norm` | `Normalize` 或 `None` | 可选的图像归一化变换 |

**核心方法：**

| 方法 | 签名 | 说明 |
|------|------|------|
| `forward` | `(images: [b, 3, H, W]) → [b, n_patch, d]` | 输入图像张量，输出 patch embedding 序列 |
| `feature_select` | `(image_forward_outs) → Tensor` | 从 ViT 输出中选择指定层和特征类型 |
| `build_vision_tower` | `(params) → (model, kwargs)` | 根据模型名称构建 SigLIP、SAM 或 HuggingFace CLIP 模型 |

---

### VisionTransformer

| 项目 | 内容 |
|------|------|
| **文件** | `janus/models/siglip_vit.py` |
| **父类** | `nn.Module` |
| **用途** | 标准 Vision Transformer 实现，作为 SigLIP 视觉编码器的核心 |

**核心属性：**

| 属性 | 类型 | 说明 |
|------|------|------|
| `patch_embed` | `PatchEmbed` | 将图像切分为 patch 并映射为 embedding |
| `pos_embed` | `nn.Parameter` | 可学习的位置编码，形状 `[1, num_patches, embed_dim]` |
| `cls_token` | `nn.Parameter` 或 `None` | 可选的 CLS token |
| `blocks` | `nn.Sequential[Block]` | Transformer Block 序列，每个 Block 包含 Attention + MLP |
| `norm` | `LayerNorm` | 最终的 Layer Normalization |
| `embed_dim` | `int` | embedding 维度，如 SigLIP-Large 为 1024 |

**核心方法：**

| 方法 | 签名 | 说明 |
|------|------|------|
| `forward` | `(x: [b, 3, H, W]) → Tensor` | 完整前向传播：patch embedding → 位置编码 → Transformer blocks → norm |
| `forward_features` | `(x) → Tensor` | 仅提取特征，不经过分类头 |
| `_pos_embed` | `(x) → Tensor` | 添加位置编码，支持动态图像尺寸的位置编码重采样 |

---

### Attention

| 项目 | 内容 |
|------|------|
| **文件** | `janus/models/siglip_vit.py` |
| **父类** | `nn.Module` |
| **用途** | 多头自注意力模块，支持 `F.scaled_dot_product_attention` 融合加速 |

**核心属性：** `qkv`（`nn.Linear`）、`q_norm`、`k_norm`、`proj`（输出投影）、`num_heads`、`head_dim`、`scale`

---

### Block

| 项目 | 内容 |
|------|------|
| **文件** | `janus/models/siglip_vit.py` |
| **父类** | `nn.Module` |
| **用途** | 标准 Transformer Block——Pre-Norm + Attention + MLP，支持 LayerScale 和 DropPath |

**核心属性：** `norm1`、`attn`（`Attention`）、`ls1`（`LayerScale`）、`norm2`、`mlp`（`Mlp`）、`ls2`、`drop_path1`、`drop_path2`

---

## 3. 投影层

### MlpProjector

| 项目 | 内容 |
|------|------|
| **文件** | `janus/models/projector.py` |
| **父类** | `nn.Module` |
| **用途** | 将视觉编码器的输出映射到语言模型的 embedding 空间，在理解侧和生成侧均使用 |

**支持的投影类型：**

| `projector_type` | 结构 | 说明 |
|------------------|------|------|
| `"identity"` | `nn.Identity` | 恒等映射，不做变换 |
| `"linear"` | `nn.Linear(input_dim, n_embed)` | 单层线性投影 |
| `"mlp_gelu"` | `Linear → [GELU → Linear] * (depth-1)` | 多层 MLP，深度由 `cfg.depth` 控制 |
| `"low_high_hybrid_split_mlp_gelu"` | 双路投影 + 拼接 + MLP | 分别处理高分辨率和低分辨率特征后拼接 |

**核心属性：**

| 属性 | 类型 | 说明 |
|------|------|------|
| `cfg` | `AttrDict` | 配置，包含 `input_dim`、`n_embed`、`depth`、`projector_type` |
| `layers` | `nn.Module` | 主投影网络 |
| `high_up_proj` | `nn.Linear` | 仅 hybrid 模式：高分辨率特征的投影层 |
| `low_up_proj` | `nn.Linear` | 仅 hybrid 模式：低分辨率特征的投影层 |

**核心方法：**

| 方法 | 签名 | 说明 |
|------|------|------|
| `forward` | `(x_or_tuple) → [b, s, c]` | 接受单个 Tensor 或 `(high_x, low_x)` 元组，输出投影后的特征 |

---

## 4. VQ 离散化模块

### VQModel

| 项目 | 内容 |
|------|------|
| **文件** | `janus/models/vq_model.py` |
| **父类** | `nn.Module` |
| **用途** | VQ-VAE 完整模型，将图像编码为离散 token 序列，在生成侧用作视觉 tokenizer |

**核心属性：**

| 属性 | 类型 | 说明 |
|------|------|------|
| `encoder` | `Encoder` | CNN 编码器，逐级下采样 |
| `decoder` | `Decoder` | CNN 解码器，逐级上采样 |
| `quantize` | `VectorQuantizer` | 向量量化层，执行码本查找 |
| `quant_conv` | `nn.Conv2d` | 编码器输出到码本维度的 1x1 卷积 |
| `post_quant_conv` | `nn.Conv2d` | 码本维度到解码器输入的 1x1 卷积 |

**核心方法：**

| 方法 | 签名 | 说明 |
|------|------|------|
| `encode` | `(x) → (quant, emb_loss, info)` | 编码 + 量化 |
| `decode` | `(quant) → Tensor` | 从量化表示解码为图像 |
| `decode_code` | `(code_b, shape) → Tensor` | 从离散 code 直接解码为图像 |
| `forward` | `(input) → (dec, diff)` | 完整的 encode → quantize → decode 前向流程 |

---

### VectorQuantizer

| 项目 | 内容 |
|------|------|
| **文件** | `janus/models/vq_model.py` |
| **父类** | `nn.Module` |
| **用途** | 向量量化核心模块，维护码本并执行最近邻查找 |

**核心属性：**

| 属性 | 类型 | 说明 |
|------|------|------|
| `n_e` | `int` | 码本大小，默认 16384 |
| `e_dim` | `int` | 码本向量维度，默认 8 |
| `embedding` | `nn.Embedding` | 码本嵌入矩阵 |
| `beta` | `float` | commitment loss 系数，默认 0.25 |
| `l2_norm` | `bool` | 是否对码本向量做 L2 归一化 |
| `entropy_loss_ratio` | `float` | 熵损失系数 |

**核心方法：**

| 方法 | 签名 | 说明 |
|------|------|------|
| `forward` | `(z) → (z_q, losses, info)` | 执行量化：计算距离 → 找最近码本 → straight-through 梯度传递 |
| `get_codebook_entry` | `(indices, shape) → Tensor` | 根据索引从码本中查找向量并 reshape |

---

### Encoder

| 项目 | 内容 |
|------|------|
| **文件** | `janus/models/vq_model.py` |
| **父类** | `nn.Module` |
| **用途** | VQ-VAE 的 CNN 编码器，通过多级 ResNet Block 和下采样将图像压缩为潜在表示 |

**核心属性：**

| 属性 | 类型 | 说明 |
|------|------|------|
| `conv_in` | `nn.Conv2d` | 输入卷积，3 通道 → `ch` 通道 |
| `conv_blocks` | `nn.ModuleList` | 多级卷积块，每级包含 `ResnetBlock` + `AttnBlock`（最后一级）+ `Downsample` |
| `mid` | `nn.ModuleList` | 中间层：ResNet → Attention → ResNet |
| `conv_out` | `nn.Conv2d` | 输出卷积，映射到 `z_channels` |
| `num_resolutions` | `int` | 分辨率级数，由 `ch_mult` 长度决定（默认 5 级） |

---

### Decoder

| 项目 | 内容 |
|------|------|
| **文件** | `janus/models/vq_model.py` |
| **父类** | `nn.Module` |
| **用途** | VQ-VAE 的 CNN 解码器，通过多级 ResNet Block 和上采样从潜在表示重建图像 |

**核心属性：**

| 属性 | 类型 | 说明 |
|------|------|------|
| `conv_in` | `nn.Conv2d` | 输入卷积，`z_channels` → 最高级通道数 |
| `mid` | `nn.ModuleList` | 中间层：ResNet → Attention → ResNet |
| `conv_blocks` | `nn.ModuleList` | 多级卷积块（逆序），每级包含 `ResnetBlock` + `AttnBlock` + `Upsample` |
| `conv_out` | `nn.Conv2d` | 输出卷积，映射到 3 通道 RGB |
| `last_layer` | `property` | 返回 `conv_out.weight`，常用于计算感知损失 |

---

## 5. 数据处理

### VLChatProcessor

| 项目 | 内容 |
|------|------|
| **文件** | `janus/models/processing_vlm.py` |
| **父类** | `ProcessorMixin` |
| **用途** | 多模态对话处理器，负责将对话文本和图像统一处理为模型输入 |

**核心属性：**

| 属性 | 类型 | 说明 |
|------|------|------|
| `image_processor` | `VLMImageProcessor` | 图像预处理器 |
| `tokenizer` | `LlamaTokenizerFast` | 文本分词器 |
| `image_tag` | `str` | 图像占位符标记，默认 `"<image_placeholder>"` |
| `image_start_tag` | `str` | 图像序列开始标记，`"<begin_of_image>"` |
| `image_end_tag` | `str` | 图像序列结束标记，`"<end_of_image>"` |
| `num_image_tokens` | `int` | 每张图像展开的 token 数量，默认 576 |
| `sft_format` | `str` | SFT 对话模板格式，默认 `"deepseek"` |
| `ignore_id` | `int` | 训练时忽略的标签 ID，默认 -100 |

**核心方法：**

| 方法 | 签名 | 说明 |
|------|------|------|
| `__call__` | `(prompt, conversations, images, force_batchify) → Output` | 主入口，处理单条输入 |
| `process_one` | `(prompt, conversations, images) → VLChatProcessorOutput` | 处理单条输入：模板应用 → 分词 → 图像 token 插入 → 图像预处理 |
| `batchify` | `(prepare_list) → BatchedVLChatProcessorOutput` | 将多条输入组装为 batch，执行 left-padding 和 mask 构建 |
| `add_image_token` | `(image_indices, input_ids) → (input_ids, num_image_tokens)` | 在 `<image_placeholder>` 位置插入 `<begin_of_image>` + 576 个图像 token + `<end_of_image>` |
| `apply_sft_template_for_multi_turn_prompts` | `(conversations, sft_format, system_prompt) → str` | 应用 SFT 对话模板 |

---

### VLChatProcessorOutput

| 项目 | 内容 |
|------|------|
| **文件** | `janus/models/processing_vlm.py` |
| **父类** | `DictOutput`（dataclass） |
| **用途** | 单条输入的处理结果 |

**字段：**

| 字段 | 类型 | 说明 |
|------|------|------|
| `sft_format` | `str` | 应用 SFT 模板后的完整对话文本 |
| `input_ids` | `torch.Tensor` | token ID 序列，包含插入的图像 token |
| `pixel_values` | `torch.Tensor` | 预处理后的图像张量 |
| `num_image_tokens` | `torch.IntTensor` | 每张图像对应的 token 数量 |

---

### BatchedVLChatProcessorOutput

| 项目 | 内容 |
|------|------|
| **文件** | `janus/models/processing_vlm.py` |
| **父类** | `DictOutput`（dataclass） |
| **用途** | 一个 batch 的处理结果，可直接送入模型 |

**字段：**

| 字段 | 类型 | 说明 |
|------|------|------|
| `sft_format` | `List[str]` | 每条输入的 SFT 格式文本 |
| `input_ids` | `torch.Tensor` | `[batch_size, max_seq_len]`，left-padded |
| `pixel_values` | `torch.Tensor` | `[batch_size, max_n_images, 3, H, W]` |
| `attention_mask` | `torch.Tensor` | `[batch_size, max_seq_len]`，标记有效 token |
| `images_seq_mask` | `torch.BoolTensor` | `[batch_size, max_seq_len]`，标记图像 token 位置 |
| `images_emb_mask` | `torch.BoolTensor` | `[batch_size, max_n_images, num_image_tokens]`，标记有效图像 embedding |

**核心方法：** `to(device, dtype)` —— 将所有张量移至指定设备和数据类型。

---

### VLMImageProcessor

| 项目 | 内容 |
|------|------|
| **文件** | `janus/models/image_processing_vlm.py` |
| **父类** | `BaseImageProcessor` |
| **用途** | 图像预处理器，执行 resize → 正方形 padding → 归一化 |

**核心属性：**

| 属性 | 类型 | 说明 |
|------|------|------|
| `image_size` | `int` | 目标图像尺寸 |
| `min_size` | `int` | 最小边长，默认 14（与 patch size 对齐） |
| `image_mean` | `Tuple[float]` | ImageNet 均值，用于归一化 |
| `image_std` | `Tuple[float]` | ImageNet 标准差，用于归一化 |
| `rescale_factor` | `float` | 像素值缩放因子，默认 `1/255` |
| `background_color` | `Tuple[int]` | 正方形 padding 的填充颜色 |

**核心方法：**

| 方法 | 签名 | 说明 |
|------|------|------|
| `preprocess` | `(images, return_tensors) → BatchFeature` | 完整预处理流水线：resize → rescale → normalize |
| `resize` | `(pil_img) → np.ndarray` | 等比缩放 + 正方形 padding |
| `default_shape` | `property → [3, image_size, image_size]` | 返回默认输出形状 |

---

## 6. JanusFlow 模块

### ShallowUViTEncoder

| 项目 | 内容 |
|------|------|
| **文件** | `janus/janusflow/models/uvit.py` |
| **父类** | `nn.Module` |
| **用途** | JanusFlow 中的浅层 U-ViT 编码器，将带噪图像和时间步信息编码为潜在特征 |

**核心属性：**

| 属性 | 类型 | 说明 |
|------|------|------|
| `time_proj` | `Timesteps` | 正弦时间步编码 |
| `time_embed` | `TimestepEmbedding` | 时间步 MLP 投影 |
| `in_conv` | `nn.Conv2d` | 输入卷积，步长默认为 4 |
| `mid_block` | `UVitBlock` 或 `None` | 可选的中间 ConvNeXt 块 |

**核心方法：**

| 方法 | 签名 | 说明 |
|------|------|------|
| `forward` | `(x, timesteps) → (x_emb, t_emb, hs)` | 编码图像并返回特征、时间嵌入和跳跃连接列表 |

---

### ShallowUViTDecoder

| 项目 | 内容 |
|------|------|
| **文件** | `janus/janusflow/models/uvit.py` |
| **父类** | `nn.Module` |
| **用途** | JanusFlow 中的浅层 U-ViT 解码器，从 LLM 隐藏状态和跳跃连接恢复图像 |

**核心属性：**

| 属性 | 类型 | 说明 |
|------|------|------|
| `mid_block` | `UVitBlock` 或 `None` | 可选的中间 ConvNeXt 块 |
| `out_convs` | `nn.ModuleList[Unpatchify]` | 多级上采样卷积，使用 PixelShuffle |
| `input_norm` | `RMSNorm` | 输入归一化层 |

**核心方法：**

| 方法 | 签名 | 说明 |
|------|------|------|
| `forward` | `(x, hs, t_emb) → Tensor` | 解码：归一化 → 拼接跳跃连接 → ConvNeXt → Unpatchify |

---

### ConvNextBlock

| 项目 | 内容 |
|------|------|
| **文件** | `janus/janusflow/models/uvit.py` |
| **父类** | `nn.Module` |
| **用途** | ConvNeXt V2 风格的卷积块，用于 UViT 中的局部特征处理，支持条件嵌入（时间步） |

**核心属性：**

| 属性 | 类型 | 说明 |
|------|------|------|
| `depthwise` | `nn.Conv2d` | 7x7 depthwise separable 卷积（`groups=channels`） |
| `norm` | `RMSNorm` | RMS 归一化 |
| `channelwise_linear_1` | `nn.Linear` | 通道级 FFN 第一层（扩展 `res_ffn_factor` 倍） |
| `channelwise_act` | `nn.GELU` | GELU 激活 |
| `channelwise_norm` | `GlobalResponseNorm` | 全局响应归一化（GRN） |
| `channelwise_linear_2` | `nn.Linear` | 通道级 FFN 第二层（压缩回原始维度） |
| `cond_embeds_mapper` | `nn.Linear` | 条件嵌入映射，输出 `scale` 和 `shift` |

**前向流程：** `x → Depthwise Conv → RMSNorm → FFN → GRN → Residual → Conditional Scale/Shift`

---

## 辅助类型速查

| 类名 | 文件 | 说明 |
|------|------|------|
| `VisionConfig` | `janus/models/modeling_vlm.py` | 理解侧视觉编码器配置 |
| `AlignerConfig` | `janus/models/modeling_vlm.py` | 理解侧对齐层配置 |
| `GenVisionConfig` | `janus/models/modeling_vlm.py` | 生成侧视觉配置 |
| `GenAlignerConfig` | `janus/models/modeling_vlm.py` | 生成侧对齐层配置 |
| `GenHeadConfig` | `janus/models/modeling_vlm.py` | 生成侧预测头配置 |
| `SigLIPVisionCfg` | `janus/models/siglip_vit.py` | SigLIP 模型参数的 dataclass |
| `ModelArgs` | `janus/models/vq_model.py` | VQ 模型参数的 dataclass（codebook_size=16384，codebook_embed_dim=8 等） |
| `VLMImageProcessorConfig` | `janus/models/image_processing_vlm.py` | 图像处理器的持久化配置 |
| `DictOutput` | `janus/models/processing_vlm.py` | 支持字典式访问的基类 |
| `ResnetBlock` | `janus/models/vq_model.py` | VQ 编解码器中的残差卷积块 |
| `AttnBlock` | `janus/models/vq_model.py` | VQ 编解码器中的自注意力块 |
| `Downsample` | `janus/models/vq_model.py` | VQ 编解码器中的 2x 下采样层 |
| `Upsample` | `janus/models/vq_model.py` | VQ 编解码器中的 2x 上采样层 |
| `LayerScale` | `janus/models/siglip_vit.py` | ViT 中的可学习缩放参数 |
| `Patchify` | `janus/janusflow/models/uvit.py` | 图像 → patch 嵌入（Conv + RMSNorm） |
| `Unpatchify` | `janus/janusflow/models/uvit.py` | patch → 图像（RMSNorm + Conv + PixelShuffle） |
| `UVitBlock` | `janus/janusflow/models/uvit.py` | U-ViT 中的基本单元，包含多个 ConvNextBlock + 可选的上/下采样 |
| `GlobalResponseNorm` | `janus/janusflow/models/uvit.py` | 全局响应归一化，用于 ConvNeXt V2 |
| `Downsample2D` | `janus/janusflow/models/uvit.py` | UViT 中的 2D 下采样层 |
| `Upsample2D` | `janus/janusflow/models/uvit.py` | UViT 中的 2D 上采样层 |
