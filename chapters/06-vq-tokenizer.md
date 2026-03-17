# 第六章 VQ 图像分词器

> 在 Janus 的生成通路中，VQ（Vector Quantization）图像分词器扮演着"视觉词典"的角色。它将连续的像素空间离散化为有限的视觉 token 集合，使得图像生成可以被建模为自回归的 token 预测任务。本章将深入剖析 VQModel 的完整架构，包括编码器、向量量化器和解码器的实现细节。

## VQModel 的整体架构

```
# 文件: janus/models/vq_model.py L466-513
class VQModel(nn.Module):
    def __init__(self, config: ModelArgs):
        super().__init__()
        self.encoder = Encoder(
            ch_mult=config.encoder_ch_mult,
            z_channels=config.z_channels, dropout=config.dropout_p)
        self.decoder = Decoder(
            ch_mult=config.decoder_ch_mult,
            z_channels=config.z_channels, dropout=config.dropout_p)
        self.quantize = VectorQuantizer(
            config.codebook_size, config.codebook_embed_dim,
            config.commit_loss_beta, config.entropy_loss_ratio,
            config.codebook_l2_norm, config.codebook_show_usage)
        self.quant_conv = nn.Conv2d(config.z_channels, config.codebook_embed_dim, 1)
        self.post_quant_conv = nn.Conv2d(config.codebook_embed_dim, config.z_channels, 1)
```

数据流为：`图像 → Encoder → quant_conv → VectorQuantizer → post_quant_conv → Decoder → 重建图像`。注意 `quant_conv` 和 `post_quant_conv` 是两个 1x1 卷积，分别将编码器输出从 256 维压缩到 8 维（进入量化器），以及从 8 维扩展回 256 维（送入解码器）。这种瓶颈设计迫使量化器用极少的维度捕获最核心的视觉信息。

## 默认参数配置

```
# 文件: janus/models/vq_model.py L31-43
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
```

16384 个 codebook 条目，每个仅 8 维——这是一个极端的压缩比。作为对比，VQGAN 通常使用 256 维的 codebook embedding。Janus 之所以能用如此低的维度，关键在于 `codebook_l2_norm=True`：所有向量都被 L2 归一化到单位球面上，使得距离计算变成角度比较，在低维空间中仍然有效。

## Encoder：卷积下采样

```
# 文件: janus/models/vq_model.py L46-124
class Encoder(nn.Module):
    def __init__(self, in_channels=3, ch=128, ch_mult=(1, 1, 2, 2, 4),
                 num_res_blocks=2, norm_type="group", dropout=0.0,
                 resamp_with_conv=True, z_channels=256):
```

Encoder 是一个经典的卷积下采样网络。`ch_mult=(1, 1, 2, 2, 4)` 定义了 5 个分辨率级别，通道数依次为 128、128、256、256、512。每个级别包含 2 个 ResNet Block，最后 4 个级别之间各有一次 2 倍下采样。

对于 384x384 的输入图像，经过 4 次下采样后变为 24x24 的特征图（384 / 2^4 = 24），产生 576 个空间位置——恰好与 SigLIP ViT 的 576 个 patch token 对应。这不是巧合，而是有意为之的设计，使得理解侧和生成侧的 token 序列长度一致。

在最高分辨率级别（`i_level == self.num_resolutions - 1`），Encoder 额外添加了自注意力层 `AttnBlock`，用于在最小的特征图上捕获全局依赖。

## VectorQuantizer：码本与量化

```
# 文件: janus/models/vq_model.py L217-282
class VectorQuantizer(nn.Module):
    def __init__(self, n_e, e_dim, beta, entropy_loss_ratio, l2_norm, show_usage):
        self.embedding = nn.Embedding(self.n_e, self.e_dim)
        self.embedding.weight.data.uniform_(-1.0 / self.n_e, 1.0 / self.n_e)
        if self.l2_norm:
            self.embedding.weight.data = F.normalize(self.embedding.weight.data, p=2, dim=-1)
```

码本初始化为均匀分布，然后进行 L2 归一化。量化过程的核心是寻找最近邻：

```
# 文件: janus/models/vq_model.py L236-258
def forward(self, z):
    z = torch.einsum("b c h w -> b h w c", z).contiguous()
    z_flattened = z.view(-1, self.e_dim)
    if self.l2_norm:
        z = F.normalize(z, p=2, dim=-1)
        z_flattened = F.normalize(z_flattened, p=2, dim=-1)
        embedding = F.normalize(self.embedding.weight, p=2, dim=-1)
    # 计算 L2 距离：||z - e||^2 = ||z||^2 + ||e||^2 - 2<z, e>
    d = (torch.sum(z_flattened**2, dim=1, keepdim=True)
         + torch.sum(embedding**2, dim=1)
         - 2 * torch.einsum("bd,dn->bn", z_flattened, torch.einsum("n d -> d n", embedding)))
    min_encoding_indices = torch.argmin(d, dim=1)
    z_q = embedding[min_encoding_indices].view(z.shape)
```

L2 距离通过展开 `(z-e)^2 = z^2 + e^2 - 2ze` 来计算，避免了显式广播。在 L2 归一化后，`||z||^2` 和 `||e||^2` 均为 1，距离退化为 `2 - 2<z, e>`，等价于余弦相似度的单调变换。

### 训练损失

```
# 文件: janus/models/vq_model.py L267-270
if self.training:
    vq_loss = torch.mean((z_q - z.detach()) ** 2)
    commit_loss = self.beta * torch.mean((z_q.detach() - z) ** 2)
```

VQ 训练涉及两个关键损失。**VQ Loss** 更新码本，使码本向量靠近编码器输出（对 `z` 做 detach，梯度只流向码本）。**Commitment Loss** 更新编码器，使编码器输出靠近最近的码本向量（对 `z_q` 做 detach，梯度只流向编码器），权重系数 `beta=0.25`。

### 梯度直通

```
# 文件: janus/models/vq_model.py L273
z_q = z + (z_q - z).detach()
```

这行代码实现了 Straight-Through Estimator（STE）。由于 `argmin` 操作不可微，这里用一个巧妙的恒等式：前向传播时 `z_q` 就是量化后的值，反向传播时梯度直接从 `z_q` 传到 `z`（因为 `(z_q - z).detach()` 的梯度为零）。这使得梯度可以穿过离散的量化操作。

## 解码与生成

在图像生成场景中，LLM 自回归预测出 576 个离散 token ID 后，通过 `decode_code` 方法重建图像：

```
# 文件: janus/models/vq_model.py L505-508
def decode_code(self, code_b, shape=None, channel_first=True):
    quant_b = self.quantize.get_codebook_entry(code_b, shape, channel_first)
    dec = self.decode(quant_b)
    return dec
```

`get_codebook_entry` 根据 token ID 查找码本向量并 reshape 为空间特征图，然后经过 `post_quant_conv` 和 Decoder 上采样恢复为图像像素。

## 设计权衡

16384 个 codebook 条目在表达力和训练难度之间取得了平衡。更大的码本能表示更多视觉细节，但也更容易出现"码本坍塌"——大量条目未被使用。`codebook_show_usage` 参数正是用于监控这一问题的。`entropy_loss_ratio` 默认为 0.0，意味着在标准配置中未启用熵正则化损失，但保留了接口以备调优。

8 维的极低 codebook embedding 维度是一个激进的设计选择。它极大地降低了量化器的计算开销，但也限制了单个 token 的信息承载量，需要依赖较多的 token 数量（576 个）来补偿。

## 本章小结

VQModel 通过 Encoder 下采样、VectorQuantizer 离散化、Decoder 上采样的三段式架构，实现了图像与离散 token 序列的双向转换。16384 个 8 维 L2 归一化的码本条目、Straight-Through Estimator 梯度直通、以及 VQ Loss + Commitment Loss 的双重训练机制，共同构成了 Janus 生成通路的视觉基础设施。
