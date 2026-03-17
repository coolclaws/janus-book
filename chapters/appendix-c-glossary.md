# 附录 C：名词解释

本附录收录了本书中出现的核心术语，按字母顺序排列。每个术语均给出中文解释及其在 Janus 项目中的具体含义。

---

### Aligner / Projector（对齐层 / 投影层）

将一个模态的特征空间映射到另一个模态的特征空间的神经网络模块。在 Janus 中，`MlpProjector`（`janus/models/projector.py`）负责将视觉编码器输出的特征映射到语言模型的 embedding 空间，使得图像信息可以与文本 token 在同一个序列中被 LLM 处理。

### Attention Mask（注意力掩码）

一个布尔或数值矩阵，用于控制 Transformer 中哪些位置之间可以互相"看到"。在 Janus 的 `BatchedVLChatProcessorOutput` 中，`attention_mask` 标记有效 token 的位置（排除 padding），`images_seq_mask` 进一步标记图像 token 的位置。

### Autoregressive（自回归）

一种序列生成方式，每次根据已生成的所有 token 预测下一个 token。Janus 在图像生成侧采用自回归方式，逐个预测离散图像 token，每一步都以之前的所有 token（包括文本和已生成的图像 token）为条件。

### BOS / EOS Token（序列起始 / 结束标记）

BOS（Beginning of Sequence）和 EOS（End of Sequence）是特殊 token，分别标记序列的开始和结束。在 Janus 中，类似的机制还包括 `<begin_of_image>` 和 `<end_of_image>`，用于在 token 序列中标记图像 embedding 区域的边界。

### CFG（Classifier-Free Guidance，无分类器引导）

一种在生成模型中增强条件控制的技术。推理时同时计算有条件和无条件的预测，将两者的差异放大后叠加到无条件预测上：`output = uncond + scale * (cond - uncond)`。`scale` 越大，生成结果越忠实于条件（如文本 prompt），但多样性降低。

### CLIP（Contrastive Language-Image Pre-training）

OpenAI 提出的视觉-语言对比学习模型。通过在大规模图文对上训练，使图像编码器和文本编码器的输出在同一向量空间中对齐。Janus 的理解侧使用 `CLIPVisionTower`（`janus/models/clip_encoder.py`）封装类 CLIP 的视觉编码器。

### Codebook（码本）

向量量化中的一组可学习的参考向量集合。在 Janus 的 `VectorQuantizer`（`janus/models/vq_model.py`）中，码本大小默认为 16384，每个向量维度为 8。编码器输出的连续特征通过最近邻搜索被映射到码本中最近的向量，从而实现离散化。

### Commitment Loss（承诺损失）

VQ-VAE 训练中的一种损失项，定义为 `beta * ||z_q.detach() - z||^2`，鼓励编码器的输出"靠近"对应的码本向量。在 `VectorQuantizer` 中，系数 `beta` 默认为 0.25。该损失防止编码器输出在空间中随意漂移，确保量化过程稳定。

### ConvNeXt

Meta 提出的现代化 CNN 架构，融合了 Transformer 的设计理念（如 depthwise convolution、Layer Normalization、更大的 kernel size）。Janus 的 `ConvNextBlock`（`janus/janusflow/models/uvit.py`）使用 7x7 depthwise 卷积 + GRN + GELU 的设计。

### Depthwise Separable Convolution（深度可分离卷积）

将标准卷积分解为两步：先对每个输入通道独立做空间卷积（depthwise），再用 1x1 卷积混合通道信息（pointwise）。Janus 的 `ConvNextBlock` 中使用 `groups=channels` 的 7x7 卷积实现 depthwise 部分，大幅减少参数量。

### Embedding（嵌入）

将离散符号（如 token ID）映射为连续向量的操作或结果向量。在 Janus 中，`gen_embed`（`nn.Embedding`）将图像 token ID 映射为连续向量；语言模型的 `get_input_embeddings()` 将文本 token ID 映射为向量。

### Fine-tuning（微调）

在预训练模型的基础上，使用特定任务的数据继续训练，使模型适配新任务。Janus 的训练通常分多个阶段：先冻结视觉编码器只训练 Aligner，再联合微调全部参数。

### Greedy Decoding（贪心解码）

每一步选择概率最高的 token 作为输出的解码策略。优点是确定性强、速度快；缺点是容易陷入局部最优，生成结果缺乏多样性。在图像理解任务中常用贪心解码。

### KV Cache（键值缓存）

Transformer 推理优化技术。在自回归生成中，缓存每一层已计算过的 Key 和 Value 矩阵，避免重复计算。每生成一个新 token 时，只需计算新 token 的 Q/K/V 并与缓存拼接，将推理复杂度从 O(n^2) 降至 O(n)。

### Latent Space（潜在空间）

编码器将高维输入数据（如图像）压缩后得到的低维表示所在的向量空间。在 Janus 的 VQ-VAE 中，`Encoder` 将 384x384 的图像压缩为 24x24 的特征图（通道数为 `z_channels=256`），这个低维空间即为潜在空间。

### Multimodal（多模态）

涉及多种信息模态（如文本、图像、音频）的模型或任务。Janus 是一个多模态模型，通过统一的 LLM 架构同时处理文本和图像的理解与生成。

### ODE（Ordinary Differential Equation，常微分方程）

描述函数及其导数之间关系的方程。在 JanusFlow 的 Rectified Flow 框架中，图像生成被建模为从噪声到干净图像的 ODE 轨迹。推理时通过数值求解 ODE（如 Euler 方法）逐步去噪。

### Patch Embedding（图块嵌入）

将图像切分为固定大小的 patch（如 16x16），并将每个 patch 通过线性投影或卷积映射为一个向量。`VisionTransformer`（`janus/models/siglip_vit.py`）的 `patch_embed` 属性即为 `PatchEmbed` 层，将 `[b, 3, H, W]` 的图像转换为 `[b, num_patches, embed_dim]` 的序列。

### Patchify / Unpatchify（图块化 / 反图块化）

Patchify 是将图像转换为 patch 序列的过程；Unpatchify 是其逆过程。在 JanusFlow 中，`Patchify`（`janus/janusflow/models/uvit.py`）使用 stride 卷积 + RMSNorm 实现；`Unpatchify` 使用 1x1 卷积 + PixelShuffle 实现。

### Rectified Flow（整流流）

一种基于 ODE 的生成模型范式。核心思想是学习从噪声到数据之间的"直线"传输路径。与扩散模型相比，Rectified Flow 的轨迹更直，因此可以用更少的步数完成生成。JanusFlow 在 Janus 的基础上用 Rectified Flow 替换 VQ 离散化，实现连续域的图像生成。

### SigLIP（Sigmoid Loss for Language-Image Pre-training）

Google 提出的视觉-语言预训练模型，使用 Sigmoid 损失替代 CLIP 的 Softmax 对比损失，在大批量训练时更高效。Janus 的默认视觉编码器配置为 `siglip_large_patch16_384`（`janus/models/siglip_vit.py`），具有 24 层 Transformer Block、1024 维 embedding、16x16 patch。

### Straight-Through Estimator（直通估计器）

一种处理离散操作梯度的技巧。前向传播时使用离散的量化值 `z_q`，反向传播时让梯度"直通"，即假装量化操作是恒等映射。在 `VectorQuantizer.forward()` 中通过 `z_q = z + (z_q - z).detach()` 实现。

### Token（标记）

序列模型处理的基本单元。在文本中，一个 token 通常是一个词或子词；在 Janus 的图像生成中，一个图像 token 对应码本中的一个离散 code，每张图像由 576 个 token 表示。

### Top-p Sampling（核采样）

一种随机解码策略，也称为 nucleus sampling。从概率分布中选取累积概率达到阈值 p 的最小 token 集合，然后在该集合中按归一化后的概率随机采样。相比 Top-k 采样，Top-p 能自适应地调整候选集大小，在图像生成任务中常用以兼顾质量和多样性。

### UViT（U-shaped Vision Transformer）

一种结合 U-Net 跳跃连接结构和 Vision Transformer 的混合架构。在 JanusFlow 中，`ShallowUViTEncoder` 和 `ShallowUViTDecoder`（`janus/janusflow/models/uvit.py`）构成浅层 U-ViT，通过跳跃连接将编码器特征传递给解码器，中间由 LLM 的 Transformer 层处理全局信息。

### ViT（Vision Transformer）

将 Transformer 架构应用于图像处理的模型。核心思想是将图像切分为 patch 序列，类比 NLP 中的 token 序列，然后用标准 Transformer 处理。Janus 中的 `VisionTransformer`（`janus/models/siglip_vit.py`）即为 ViT 的实现。

### VQ（Vector Quantization，向量量化）

将连续向量映射为离散码本索引的技术。通过在码本中找到与输入向量距离最近的条目，用其索引替代原始向量。Janus 中的 `VectorQuantizer`（`janus/models/vq_model.py`）使用 L2 距离度量，并可选地对向量做 L2 归一化。

### VQ-VAE（Vector Quantized Variational Autoencoder）

结合向量量化和变分自编码器的生成模型。Encoder 将图像压缩为连续特征，VQ 层将其离散化为码本索引序列，Decoder 从离散码本向量重建图像。Janus 的 `VQModel`（`janus/models/vq_model.py`）即为此架构，码本大小 16384，下采样比例为 16 倍。
