# 第四章 视觉编码器

> 理解侧的视觉编码器是 Janus 感知图像世界的"眼睛"。本章将深入分析 CLIPVisionTower 的多后端支持架构和 SigLIP ViT 的具体实现，理解图像如何从像素矩阵转化为语义特征序列。

## CLIPVisionTower：统一的视觉编码接口

`CLIPVisionTower` 并不是某个特定的视觉编码器，而是一个**适配器层**，它为多种 ViT 后端提供统一的接口。这一设计使得更换底层视觉模型只需修改配置参数。

```
# 文件: janus/models/clip_encoder.py L30-68
class CLIPVisionTower(nn.Module):
    def __init__(self, model_name="siglip_large_patch16_384",
                 image_size=336, select_feature="patch",
                 select_layer=-2, select_layers=None,
                 ckpt_path="", pixel_mean=None, pixel_std=None, **kwargs):
        super().__init__()
        self.model_name = model_name
        self.select_feature = select_feature
        self.select_layer = select_layer
        self.select_layers = select_layers
        vision_tower_params = {
            "model_name": model_name, "image_size": image_size,
            "ckpt_path": ckpt_path, "select_layer": select_layer,
        }
        vision_tower_params.update(kwargs)
        self.vision_tower, self.forward_kwargs = self.build_vision_tower(vision_tower_params)
```

构造函数中有两个关键参数值得注意。`select_layer` 控制从 ViT 的哪一层提取特征——默认值 `-2` 意味着取倒数第二层，这是视觉-语言模型中的常见做法，因为最后一层通常过于特化于预训练目标，倒数第二层保留了更通用的语义信息。`select_feature` 控制特征选取策略，后面会详细分析。

### 多后端构建

```
# 文件: janus/models/clip_encoder.py L70-86
def build_vision_tower(self, vision_tower_params):
    if self.model_name.startswith("siglip"):
        self.select_feature = "same"
        vision_tower = create_siglip_vit(**vision_tower_params)
        forward_kwargs = dict()
    elif self.model_name.startswith("sam"):
        vision_tower = create_sam_vit(**vision_tower_params)
        forward_kwargs = dict()
    else:  # huggingface
        from transformers import CLIPVisionModel
        vision_tower = CLIPVisionModel.from_pretrained(**vision_tower_params)
        forward_kwargs = dict(output_hidden_states=True)
    return vision_tower, forward_kwargs
```

三种后端各有特点：SigLIP 是 Janus 的默认选择，它是 Google 提出的 sigmoid 损失对比学习模型，不需要 softmax 归一化，因此对 batch size 不敏感。SAM 后端适合需要精细空间定位的场景。HuggingFace CLIP 则是通用的兜底选择。

注意 SigLIP 后端时，`select_feature` 被强制设为 `"same"`——因为 SigLIP ViT 的实现已在内部处理了层选择，直接返回 Tensor 而非包含 `hidden_states` 的对象。

### 特征选取策略

```
# 文件: janus/models/clip_encoder.py L88-105
def feature_select(self, image_forward_outs):
    if isinstance(image_forward_outs, torch.Tensor):
        image_features = image_forward_outs
    else:
        image_features = image_forward_outs.hidden_states[self.select_layer]
    if self.select_feature == "patch":
        image_features = image_features[:, 1:]     # 去掉 CLS token
    elif self.select_feature == "cls_patch":
        image_features = image_features              # 保留 CLS + patch
    elif self.select_feature == "same":
        image_features = image_features              # 不做处理
    return image_features
```

`"patch"` 模式去除了 CLS token（`[:, 1:]`），只保留 patch 特征。这是因为在作为 LLM 输入时，每个 patch 对应图像的一个空间位置，CLS token 的全局信息反而可能引入噪声。`"same"` 模式用于 SigLIP，因为 SigLIP ViT 默认不使用 CLS token（`class_token=False`）。

## SigLIP ViT 的实现细节

### Patch Embedding

```
# 文件: janus/models/siglip_vit.py L359-367
self.patch_embed = embed_layer(
    img_size=img_size, patch_size=patch_size,
    in_chans=in_chans, embed_dim=embed_dim,
    bias=not pre_norm,
    dynamic_img_pad=dynamic_img_pad,
    **embed_args,
)
```

`PatchEmbed`（来自 timm 库）将输入图像分割为不重叠的 patch，每个 patch 通过一个卷积层映射为 `embed_dim` 维向量。对于 384x384 图像和 16x16 的 patch_size，产生 24x24=576 个 patch token。

### 位置编码与 Transformer Block

```
# 文件: janus/models/siglip_vit.py L379
self.pos_embed = nn.Parameter(torch.randn(1, embed_len, embed_dim) * 0.02)
```

位置编码采用可学习的绝对位置嵌入，初始化为小随机值（标准差 0.02）。每个 Transformer Block 的结构遵循标准的 Pre-Norm 设计：

```
# 文件: janus/models/siglip_vit.py L253-256
def forward(self, x):
    x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x))))
    x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
    return x
```

这里的残差连接包含了可选的 `LayerScale`（`self.ls1`、`self.ls2`）和 `DropPath`。LayerScale 用一个可学习的标量缩放每个残差分支的输出，有助于深层网络的训练稳定性。

### 层选择的实现

```
# 文件: janus/models/siglip_vit.py L653-654
if select_layer <= 0:
    layers = min(vision_cfg.layers, vision_cfg.layers + select_layer + 1)
```

`create_siglip_vit` 工厂函数中，`select_layer=-2` 会将实际构建的 Transformer 深度截断为 `27 + (-2) + 1 = 26` 层。这意味着 Janus 直接不构建最后一层的参数，而非构建完整模型后再丢弃——这是一个节省内存的巧妙做法。

### 预设配置

```
# 文件: janus/models/siglip_vit.py L606-637
SigLIP_MODEL_CONFIG = {
    "siglip_so400m_patch14_384": {
        "image_size": 336, "patch_size": 14, "width": 1152,
        "layers": 27, "heads": 16, "mlp_ratio": 3.7362,
    },
    "siglip_large_patch16_384": {
        "image_size": 384, "patch_size": 16, "width": 1024,
        "layers": 24, "heads": 16, "mlp_ratio": 4,
    },
}
```

Janus 提供了两种 SigLIP 配置。`so400m` 变体更宽（1152 维）更深（27 层），使用非标准的 mlp_ratio（3.7362）。`large` 变体尺寸适中（1024 维，24 层），使用标准 4 倍 MLP 扩展比。

## 设计权衡

CLIPVisionTower 的多后端设计增加了代码复杂度，但带来了实验灵活性。选择通过截断层数而非后处理来实现 `select_layer`，节省了内存但也意味着切换层选择需要重新构建模型。Attention 实现中硬编码了 `self.fused_attn = True`，优先保证推理性能，但牺牲了对不支持 Flash Attention 环境的兼容性。

## 本章小结

Janus 的理解侧视觉编码分为两个层次：`CLIPVisionTower` 提供统一接口和特征选取策略，`SigLIP ViT` 实现具体的视觉特征提取。SigLIP ViT 采用标准的 Patch Embedding + 可学习位置编码 + Transformer Block 架构，通过层截断实现特征层选择。这种设计在保持高质量语义特征提取的同时，为后端替换提供了充分的灵活性。
