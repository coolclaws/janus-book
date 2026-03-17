## 第十二章：UViT 扩散模型

> JanusFlow 的生成路径需要一个能够在连续像素空间中建模速度场的网络。传统的 UNet 过于庞大，而纯 Transformer 又缺乏局部感知能力。JanusFlow 选择了一种折中方案——ShallowUViT，一个结合了卷积局部特征提取和 Transformer 全局推理的轻量级架构。

### ShallowUViTEncoder：从像素到特征

ShallowUViTEncoder 负责将带噪图像编码为 LLM 可处理的 embedding。

```python
# 文件: janus/janusflow/models/uvit.py L572-641
class ShallowUViTEncoder(nn.Module):
    def __init__(
        self,
        input_channels=3,
        stride=4,
        kernel_size=7,
        block_out_channels=(768,),
        layers_in_middle=2,
        hidden_size=2048,
        ...
    ):
```

它的结构出奇地简洁：一个卷积输入层 + 一个可选的中间块。`stride=4` 配合 `kernel_size=7` 的卷积将输入分辨率降低 4 倍。对于 192x192 的输入（在 48x48 的 latent 上操作时，经过 VAE 已经降过一次分辨率），输出空间分辨率为 48/4=12，但实际代码中 `padding` 会调整最终的空间大小。

为什么叫"Shallow"？因为相比标准 UViT（通常包含多个下采样/上采样层），这里只有一个卷积层和最多两个 ConvNextBlock。深度模型的表达力由 LLM 提供，UViT 编码器/解码器只需要完成"浅层"的空间变换和条件注入。

### 时间步嵌入：Fourier 基

扩散/流模型需要知道当前的去噪步骤。ShallowUViTEncoder 使用 Fourier 位置编码来实现时间步嵌入：

```python
# 文件: janus/janusflow/models/uvit.py L591-596
self.time_proj = Timesteps(
    block_out_channels[0], flip_sin_to_cos=True, downscale_freq_shift=0
)
self.time_embed = TimestepEmbedding(
    block_out_channels[0], hidden_size, sample_proj_bias=use_bias
)
```

`Timesteps` 来自 diffusers 库，实现了标准的正弦余弦位置编码。`flip_sin_to_cos=True` 让 cos 在前、sin 在后，这是 diffusers 的默认约定。`TimestepEmbedding` 则是一个两层 MLP，将 Fourier 特征投影到 `hidden_size=2048` 维度（与 LLM 隐藏维度一致）。

前向传播中，时间嵌入的计算如下：

```python
# 文件: janus/janusflow/models/uvit.py L628-641
def forward(self, x, timesteps):
    bs = x.shape[0]
    dtype = x.dtype
    t_emb = self.time_proj(timesteps.flatten()).view(bs, -1).to(dtype)
    t_emb = self.time_embed(t_emb)
    x_emb = self.in_conv(x)
    if self.mid_block is not None:
        x_emb = self.mid_block(x_emb, t_emb)
    hs = [x_emb]
    return x_emb, t_emb, hs
```

返回三个值：空间特征 `x_emb`、时间嵌入 `t_emb`（将传递给 LLM）和中间特征列表 `hs`（用于解码器的 skip connection）。这个三元组的设计让编码器和解码器之间形成了一个小型的 U 型连接。

### ConvNextBlock：条件化的局部特征提取

这是 UViT 的核心计算单元，融合了 ConvNeXt 的高效卷积设计和条件化机制：

```python
# 文件: janus/janusflow/models/uvit.py L373-427
class ConvNextBlock(nn.Module):
    def __init__(self, channels, norm_eps, elementwise_affine,
                 use_bias, hidden_dropout, hidden_size, res_ffn_factor=4):
        super().__init__()
        self.depthwise = nn.Conv2d(
            channels, channels, kernel_size=7, padding=3, groups=channels, bias=use_bias
        )
        self.norm = RMSNorm(channels, norm_eps)
        self.channelwise_linear_1 = nn.Linear(channels, int(channels * res_ffn_factor))
        self.channelwise_act = nn.GELU()
        self.channelwise_norm = GlobalResponseNorm(int(channels * res_ffn_factor))
        self.channelwise_linear_2 = nn.Linear(int(channels * res_ffn_factor), channels)
        self.cond_embeds_mapper = nn.Linear(hidden_size, channels * 2, use_bias)
```

结构分为三部分：

**深度可分离卷积**（`depthwise`）：`groups=channels` 使得每个通道独立做 7x7 卷积。这大幅减少了参数量（从 `C*C*7*7` 降到 `C*7*7`），同时保留了足够的局部感受野。

**通道混合网络**：RMSNorm → Linear(扩展 4 倍) → GELU → GlobalResponseNorm → Linear(压缩回来)。`GlobalResponseNorm`（GRN）是 ConvNeXt V2 引入的归一化层，通过计算全局 L2 范数来调制特征：

```python
# 文件: janus/janusflow/models/uvit.py L137-148
class GlobalResponseNorm(nn.Module):
    def forward(self, x):
        gx = torch.norm(x, p=2, dim=(1, 2), keepdim=True)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + 1e-6)
        return torch.addcmul(self.bias, (self.weight * nx + 1), x, value=1)
```

GRN 的作用是让每个通道根据其全局响应强度来调节自身，避免某些通道"主导"特征表示。

**条件化 scale/shift**：通过 `cond_embeds_mapper` 将时间嵌入映射为 scale 和 shift 参数：

```python
# 文件: janus/janusflow/models/uvit.py L421-425
scale, shift = self.cond_embeds_mapper(F.silu(cond_embeds)).chunk(2, dim=1)
x = torch.addcmul(
    shift[:, :, None, None], x, (1 + scale)[:, :, None, None], value=1
)
```

这实现了经典的 adaptive normalization：`x = x * (1 + scale) + shift`。时间步信息通过这种仿射变换注入到每个空间位置。注意条件化发生在残差连接**之后**（`x = x + x_res` 之后），这与标准 DiT 的做法不同，后者通常在残差连接之前做条件化。

### Patchify 和 Unpatchify

Patchify 层将图像分割成不重叠的 patch 并投影到高维空间：

```python
# 文件: janus/janusflow/models/uvit.py L430-458
class Patchify(nn.Module):
    def __init__(self, in_channels, block_out_channels, patch_size, ...):
        self.patch_conv = nn.Conv2d(
            in_channels, block_out_channels,
            kernel_size=kernel_size, stride=patch_size, bias=bias
        )
        self.norm = RMSNorm(block_out_channels, eps)
```

Unpatchify 则是逆过程，使用 `PixelShuffle` 将特征上采样回原始分辨率：

```python
# 文件: janus/janusflow/models/uvit.py L461-483
class Unpatchify(nn.Module):
    def __init__(self, in_channels, out_channels, patch_size, ...):
        self.unpatch_conv = nn.Conv2d(
            in_channels, out_channels * patch_size * patch_size, kernel_size=1
        )
        self.pixel_shuffle = nn.PixelShuffle(patch_size)
```

`PixelShuffle` 的原理是将通道维度的信息"重排"到空间维度：一个 `[B, C*r*r, H, W]` 的张量被变换为 `[B, C, H*r, W*r]`。这比转置卷积更不容易产生棋盘格伪影。

### ShallowUViTDecoder：从 LLM 回到像素

```python
# 文件: janus/janusflow/models/uvit.py L644-714
class ShallowUViTDecoder(nn.Module):
    def __init__(self, in_channels=768, out_channels=3,
                 block_out_channels=(768,), upsamples=2, ...):
```

解码器的 `forward` 方法展示了与编码器的 skip connection：

```python
# 文件: janus/janusflow/models/uvit.py L702-714
def forward(self, x, hs, t_emb):
    x = x.permute(0, 2, 3, 1)
    x = self.input_norm(x)
    x = x.permute(0, 3, 1, 2)
    x = torch.cat([x, hs.pop()], dim=1)
    if self.mid_block is not None:
        x = self.mid_block(x, t_emb)
    for out_conv in self.out_convs:
        x = out_conv(x)
    return x
```

`hs.pop()` 取出编码器保存的中间特征并与当前特征拼接。`upsamples=2` 表示通过两层 Unpatchify 将分辨率提升 4 倍（每层 2 倍），恢复到输入分辨率。最终输出是与输入同尺寸的速度场 `v`，用于 rectified flow 的 ODE 积分。

### 设计权衡

ShallowUViT 的"浅"是有意为之。传统扩散模型的 UNet 需要承担全部的去噪计算，因此需要很深的网络。但在 JanusFlow 中，LLM 承担了全局推理的角色，UViT 只需要完成空间变换和条件注入。这种分工让 UViT 可以保持轻量，但也意味着如果 LLM 的表达力不足，生成质量会受到限制。

使用 `depthwise` 卷积而非标准卷积是效率和表达力之间的权衡。7x7 的大核提供了足够的感受野，但通道间的交互完全依赖后续的 Linear 层。

### 本章小结

ShallowUViT 是 JanusFlow 生成路径的空间处理组件，由编码器和解码器构成。编码器通过卷积降维 + ConvNextBlock 提取局部特征，并生成 Fourier 时间步嵌入；解码器通过 skip connection 和 Unpatchify 将 LLM 输出还原为像素空间的速度场。ConvNextBlock 融合了深度可分离卷积、GlobalResponseNorm 和条件化 scale/shift 三种机制。整个设计刻意保持"浅层"，将全局推理交给 LLM 处理。
