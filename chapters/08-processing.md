## 第八章：输入处理与掩码

> 多模态模型的核心难题之一，是如何将图像和文本这两种截然不同的信息统一到同一个序列中。Janus 的 VLChatProcessor 就是完成这一"翻译"工作的枢纽——它把对话模板、图像预处理、token 插入和 batch 对齐四件事串联在一起，为后续的模型前向传播铺平道路。

### VLChatProcessor：整合的处理器

`VLChatProcessor` 继承自 HuggingFace 的 `ProcessorMixin`，内部组合了两个核心组件：`VLMImageProcessor`（负责图像的 resize、normalize）和 `LlamaTokenizerFast`（负责文本分词）。

```python
# 文件: janus/models/processing_vlm.py L72-76
class VLChatProcessor(ProcessorMixin):
    image_processor_class = "AutoImageProcessor"
    tokenizer_class = ("LlamaTokenizer", "LlamaTokenizerFast")
    attributes = ["image_processor", "tokenizer"]
```

构造函数中有一个值得注意的细节：如果 tokenizer 的词表中没有 `<image_placeholder>` 这个特殊 token，处理器会动态地将其添加进去。这种"按需扩展词表"的设计使得同一套 tokenizer 可以灵活适配不同的视觉任务场景。

```python
# 文件: janus/models/processing_vlm.py L102-107
image_id = self.tokenizer.vocab.get(image_tag)
if image_id is None:
    special_tokens = [image_tag]
    special_tokens_dict = {"additional_special_tokens": special_tokens}
    self.tokenizer.add_special_tokens(special_tokens_dict)
```

默认的 `num_image_tokens` 为 576，这个数字恰好等于 384/16 = 24，即 24x24 个 patch 对应的 token 数量。这是 SigLIP 视觉编码器在 384x384 分辨率、patch_size=16 下的输出长度。

### 数据输出结构

处理器定义了两个数据结构来承载处理结果。单条数据用 `VLChatProcessorOutput`，包含格式化后的文本、token 序列、像素值和图像 token 数量：

```python
# 文件: janus/models/processing_vlm.py L43-48
@dataclass
class VLChatProcessorOutput(DictOutput):
    sft_format: str
    input_ids: torch.Tensor
    pixel_values: torch.Tensor
    num_image_tokens: torch.IntTensor
```

批量数据则用 `BatchedVLChatProcessorOutput`，额外增加了 `attention_mask`、`images_seq_mask` 和 `images_emb_mask` 三个掩码张量。这三个掩码各有用途：`attention_mask` 控制 padding 位置的注意力，`images_seq_mask` 标记序列中哪些位置是图像 token，`images_emb_mask` 标记哪些图像 embedding 位置是有效的。

### add_image_token()：图像 token 插入算法

这是整个处理流程中最精巧的部分。用户在对话中使用 `<image_placeholder>` 标记图像位置，而 `add_image_token()` 会将每一个占位符替换为一整段图像 token 序列：

```python
# 文件: janus/models/processing_vlm.py L215-258
def add_image_token(self, image_indices, input_ids):
    input_slices = []
    start = 0
    for index in image_indices:
        if self.add_special_token:
            end = index + 1
        else:
            end = index
        input_slices.append(input_ids[start:end])
        input_slices.append(self.image_start_id * torch.ones((1), dtype=torch.long))
        input_slices.append(
            self.image_id * torch.ones((self.num_image_tokens,), dtype=torch.long)
        )
        input_slices.append(self.image_end_id * torch.ones((1), dtype=torch.long))
        start = index + 1
    input_slices.append(input_ids[start:])
    input_ids = torch.cat(input_slices, dim=0)
```

算法的逻辑是：遍历每个 `<image_placeholder>` 的位置索引，在该位置插入 `<begin_of_image>` + 576 个 `<image_placeholder>` + `<end_of_image>`。原来的一个占位符被扩展为 578 个 token（1+576+1），这样语言模型在序列中就能"看到"图像应该占据的精确范围。

为什么要用 begin/end 标签包裹？这是一种显式的边界标记策略。LLM 需要知道图像 embedding 的起止点，以便在注意力计算时正确区分文本和图像区域。相比于隐式的位置编码方案，这种做法更加直观且不依赖位置信息。

### batchify()：左填充与掩码对齐

当多条数据需要组成 batch 时，`batchify()` 方法负责对齐。它采用了**左填充**（left-padding）策略：

```python
# 文件: janus/models/processing_vlm.py L397-400
# left-padding
batched_attention_mask[i, -seq_len:] = 1
batched_input_ids[i, -seq_len:] = torch.LongTensor(input_ids)
batched_images_seq_mask[i, -seq_len:] = input_ids == self.image_id
```

左填充的选择不是任意的——对于自回归生成模型来说，左填充意味着序列的末尾（生成位置）是对齐的，这避免了 KV cache 在 batch 内不同样本之间产生偏移。如果使用右填充，则需要额外处理每个样本的生成起始位置，增加了实现复杂度。

`images_emb_mask` 的构建也很巧妙：它是一个三维布尔张量 `[batch, max_n_images, num_image_tokens]`，对于每张图像，前 `n_image_tokens` 个位置置为 True。这个掩码在后续的 `prepare_inputs_embeds()` 中用于从视觉编码器输出中提取有效的 embedding。

### 设计权衡

这套处理管线的一个明显限制是 `num_image_tokens` 是固定的。无论输入图像的实际内容复杂度如何，都统一占用 576 个 token 位。这简化了 batch 处理逻辑，但也意味着简单图像会"浪费" token 预算，而复杂图像可能表达不够充分。后续 Janus-Pro 通过增加输入分辨率部分缓解了这个问题。

另一个权衡在于 `DictOutput` 基类：它通过 `__getitem__` 让数据类可以像字典一样使用（`prepare_inputs["input_ids"]`），这是为了兼容 HuggingFace 生态中许多期望字典输入的 API，但代价是丢失了严格的类型检查。

### 本章小结

VLChatProcessor 是 Janus 输入管线的核心，它完成了从原始对话到模型可消费张量的全部转换。`add_image_token()` 将一个占位符展开为 578 个 token 的设计，建立了文本序列与图像 embedding 之间的精确对应关系。`batchify()` 的左填充策略和三层掩码体系，则为后续的 embedding 融合和自回归生成提供了基础设施。理解这一层的数据流转，是读懂 Janus 前向传播的前提。
