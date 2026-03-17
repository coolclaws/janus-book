# 第三章 视觉编码解耦

> 视觉编码解耦是 Janus 区别于其他统一多模态模型的核心创新。本章将深入分析这一设计的技术动机、代码实现，以及它如何从根本上消除理解与生成之间的特征冲突。

## 为什么需要解耦

在多模态模型中，"理解"和"生成"对视觉特征有截然不同的需求。

**理解任务**需要高层语义特征。当模型回答"这张图里有什么动物"时，它需要的是抽象的语义概念——"一只金毛犬在草地上奔跑"。这类特征通常是高维的（SigLIP 输出 1024 或 1152 维），包含丰富的语义信息但丢弃了像素级细节。

**生成任务**需要低层像素级特征。当模型根据文字描述生成图像时，它需要精确控制每个像素块的颜色、纹理和空间关系。VQ 分词器用仅 8 维的向量就能表示一个图像块，因为它编码的是视觉原子而非语义概念。

如果强制使用同一个编码器，它必须同时优化这两个方向：既要抽象到足以支持语义推理，又要具体到足以重建像素细节。这两个优化目标本质上是矛盾的。

## 解耦架构的代码实现

Janus 的解耦体现在 `MultiModalityCausalLM.__init__` 中两条平行的初始化链路：

```
# 文件: janus/models/modeling_vlm.py L190-219
class MultiModalityCausalLM(MultiModalityPreTrainedModel):
    def __init__(self, config: MultiModalityConfig):
        super().__init__(config)
        # === 理解通路 ===
        vision_config = config.vision_config
        vision_cls = model_name_to_cls(vision_config.cls)
        self.vision_model = vision_cls(**vision_config.params)

        aligner_config = config.aligner_config
        aligner_cls = model_name_to_cls(aligner_config.cls)
        self.aligner = aligner_cls(aligner_config.params)

        # === 生成通路 ===
        gen_vision_config = config.gen_vision_config
        gen_vision_cls = model_name_to_cls(gen_vision_config.cls)
        self.gen_vision_model = gen_vision_cls()

        gen_aligner_config = config.gen_aligner_config
        gen_aligner_cls = model_name_to_cls(gen_aligner_config.cls)
        self.gen_aligner = gen_aligner_cls(gen_aligner_config.params)
```

两条通路各自拥有独立的视觉模型和对齐器，但最终汇入同一个 LLaMA 语言模型。

## 理解通路的数据流

理解侧的核心逻辑在 `prepare_inputs_embeds` 方法中：

```
# 文件: janus/models/modeling_vlm.py L221-260
def prepare_inputs_embeds(self, input_ids, pixel_values, images_seq_mask, images_emb_mask, **kwargs):
    bs, n = pixel_values.shape[0:2]
    images = rearrange(pixel_values, "b n c h w -> (b n) c h w")
    # 步骤 1：SigLIP 编码 → Aligner 投影
    images_embeds = self.aligner(self.vision_model(images))
    # 步骤 2：重排为序列格式
    images_embeds = rearrange(images_embeds, "(b n) t d -> b (n t) d", b=bs, n=n)
    images_emb_mask = rearrange(images_emb_mask, "b n t -> b (n t)")
    # 步骤 3：获取文本 token 嵌入
    input_ids[input_ids < 0] = 0
    inputs_embeds = self.language_model.get_input_embeddings()(input_ids)
    # 步骤 4：用图像嵌入替换占位符位置
    inputs_embeds[images_seq_mask] = images_embeds[images_emb_mask]
    return inputs_embeds
```

这段代码的关键在于第 246 行：`self.aligner(self.vision_model(images))`。图像先经过 SigLIP ViT 编码为高维语义特征（shape `[b*n, 576, 1024]`），再通过 MLP Aligner 投影到 LLM 的嵌入维度（shape `[b*n, 576, 2048]`）。最后，图像嵌入通过 mask 机制替换掉输入序列中的图像占位符 token。

这里有一个值得关注的细节：`input_ids[input_ids < 0] = 0`。负数 ID 用于标记图像占位符位置，在获取文本嵌入前被清零以避免索引越界，随后这些位置的嵌入会被图像特征替换。

## 生成通路的数据流

生成侧的嵌入逻辑更为简洁：

```
# 文件: janus/models/modeling_vlm.py L262-263
def prepare_gen_img_embeds(self, image_ids: torch.LongTensor):
    return self.gen_aligner(self.gen_embed(image_ids))
```

生成过程中，LLM 自回归地预测离散图像 token ID。每个 ID 通过 `gen_embed`（一个 `nn.Embedding` 层）映射为向量，再经 `gen_aligner`（一个 MLP 投影器）投影到 LLM 嵌入空间，作为下一步的输入。

两条通路的对比非常鲜明：理解侧是 `连续图像 → ViT → Aligner → LLM`，生成侧是 `离散 token ID → Embedding → Gen Aligner → LLM`。

## 配置驱动的动态加载

解耦的灵活性还体现在组件的动态加载机制上：

```
# 文件: janus/models/modeling_vlm.py L54-70
def model_name_to_cls(cls_name):
    if "MlpProjector" in cls_name:
        cls = MlpProjector
    elif "CLIPVisionTower" in cls_name:
        cls = CLIPVisionTower
    elif "VQ" in cls_name:
        from janus.models.vq_model import VQ_models
        cls = VQ_models[cls_name]
    elif "vision_head" in cls_name:
        cls = vision_head
    else:
        raise ValueError(f"class_name {cls_name} is invalid.")
    return cls
```

通过字符串到类的映射，模型的每个组件都可以通过配置文件替换。这也是 JanusFlow 能够将 VQ 分词器替换为 rectified flow 的技术基础——只需修改 `gen_vision_config.cls` 即可。

注意 VQ 模型的导入是延迟的（`from janus.models.vq_model import VQ_models` 放在函数内部），这避免了在不需要 VQ 模型时产生不必要的导入开销。

## 设计权衡

解耦架构的代价是参数量增加。理解侧的 SigLIP ViT（约 300M 参数）和生成侧的 VQ 模型（约 70M 参数）是完全独立的参数集合。但对比共享编码器方案在两个任务上的性能妥协，这种参数开销带来了显著的性能收益。

另一个限制是理解侧和生成侧缺乏特征共享。例如，在"修改这张图的某个部分"这类需要同时理解和生成的任务中，两条通路之间没有直接的信息传递通道，只能通过语言模型间接交互。

## 本章小结

Janus 的视觉编码解耦通过为理解和生成任务分别设置独立的视觉编码器和对齐器，消除了特征冲突。理解通路（SigLIP → Aligner）处理高维语义特征，生成通路（VQ Embedding → Gen Aligner）处理离散视觉 token，两者共享同一个 LLaMA 语言模型。配置驱动的动态类加载机制进一步增强了架构的灵活性和可替换性。
