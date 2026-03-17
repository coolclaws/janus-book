# 第二章 仓库结构

> 理解一个项目的代码组织方式，是深入源码分析的第一步。Janus 仓库结构清晰，模块划分职责分明。本章将梳理目录布局、文件职责，以及模块间的依赖关系，帮助读者建立全局导航地图。

## 顶层目录布局

Janus 仓库的顶层结构如下：

```
janus-src/
├── janus/                    # 核心库代码
│   ├── models/               # Janus / Janus-Pro 模型实现
│   ├── janusflow/            # JanusFlow 模型实现
│   └── utils/                # 工具函数
├── demo/                     # Gradio 和 FastAPI 演示
├── images/                   # README 插图
├── inference.py              # 理解推理脚本
├── generation_inference.py   # 生成推理脚本
├── interactivechat.py        # 交互式对话脚本
├── pyproject.toml            # 项目配置与依赖
├── requirements.txt          # 依赖清单
└── README.md                 # 项目文档
```

顶层脚本（`inference.py`、`generation_inference.py`、`interactivechat.py`）是面向用户的入口，分别对应理解推理、生成推理和交互式对话三种使用场景。真正的模型逻辑全部封装在 `janus/` 包内。

## 核心包 `janus/models/`

这是 Janus 和 Janus-Pro 的模型实现目录，包含 6 个文件：

```
janus/models/
├── __init__.py               # 导出 VLMImageProcessor, VLChatProcessor, MultiModalityCausalLM
├── modeling_vlm.py           # 主模型类 MultiModalityCausalLM 及所有 Config 类
├── clip_encoder.py           # CLIPVisionTower：理解侧视觉编码器
├── siglip_vit.py             # SigLIP ViT 实现：VisionTransformer, Attention, Block
├── projector.py              # MlpProjector：视觉-语言对齐投影器
├── vq_model.py               # VQModel：生成侧 VQ 图像分词器
├── processing_vlm.py         # VLChatProcessor：对话模板与 tokenization
└── image_processing_vlm.py   # VLMImageProcessor：图像预处理
```

`__init__.py` 的导出设计值得注意——它只暴露了三个公开类：

```
# 文件: janus/models/__init__.py L20-28
from .modeling_vlm import MultiModalityCausalLM
from .processing_vlm import VLChatProcessor
from .image_processing_vlm import VLMImageProcessor
```

这体现了清晰的 API 边界：用户只需关注模型（`MultiModalityCausalLM`）、处理器（`VLChatProcessor`）和图像预处理器（`VLMImageProcessor`）三个入口。

## JanusFlow 子包 `janus/janusflow/`

JanusFlow 作为独立子包存在，拥有自己的模型文件集合：

```
janus/janusflow/models/
├── __init__.py
├── modeling_vlm.py           # JanusFlow 版本的 MultiModalityCausalLM
├── clip_encoder.py           # 复用相同的 CLIPVisionTower 设计
├── siglip_vit.py             # 复用相同的 SigLIP ViT
├── uvit.py                   # U-ViT：rectified flow 的视觉编解码器
├── processing_vlm.py
└── image_processing_vlm.py
```

JanusFlow 与 Janus 的关键区别在于它用 `uvit.py`（U-ViT）替换了 `vq_model.py`（VQ 分词器），同时 `modeling_vlm.py` 中增加了 `vision_gen_enc_model` 和 `vision_gen_dec_model` 等连续域生成组件。这种子包隔离的设计使得两种架构可以独立演进，互不干扰。

## 依赖关系图

模块间的依赖链条清晰且单向：

```
modeling_vlm.py
├── clip_encoder.py     → siglip_vit.py    （理解侧视觉编码）
├── projector.py                            （视觉-语言对齐）
└── vq_model.py                             （生成侧图像分词）
```

`modeling_vlm.py` 是中枢，它通过 `model_name_to_cls()` 函数动态加载各组件类。`clip_encoder.py` 依赖 `siglip_vit.py` 的 `create_siglip_vit` 工厂函数。`projector.py` 和 `vq_model.py` 是独立模块，没有相互依赖。

## 外部依赖

```
# 文件: pyproject.toml L14-22
dependencies = [
    "torch>=2.0.1",
    "transformers>=4.38.2",
    "timm>=0.9.16",
    "accelerate",
    "sentencepiece",
    "attrdict",
    "einops",
]
```

依赖列表精简，各有明确用途：`transformers` 提供 LLaMA 骨干和 AutoModel 注册机制；`timm` 提供 ViT 的基础组件（`PatchEmbed`、`DropPath` 等）；`attrdict` 用于配置对象的属性访问；`einops` 用于张量重排操作。

## 设计权衡

仓库选择将 JanusFlow 作为独立子包而非通过配置切换，这导致了 `clip_encoder.py` 和 `siglip_vit.py` 等文件的重复。好处是两种架构完全解耦，修改一方不会影响另一方；代价是维护成本增加，共享逻辑的 bug 修复需要同步到两处。

## 本章小结

Janus 仓库采用了"核心库 + 入口脚本 + 演示应用"的三层结构。核心库内部以 `modeling_vlm.py` 为中枢，通过动态类加载串联理解侧（`clip_encoder` → `siglip_vit`）、对齐层（`projector`）和生成侧（`vq_model`）三大模块。JanusFlow 作为独立子包实现架构隔离。理解这张依赖地图后，我们将在后续章节中逐一深入每个模块的实现细节。
