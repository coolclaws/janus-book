# 完整目录

## 第一部分：宏观认知

1. [项目概览](/chapters/01-overview) — Janus 是什么、解决了什么问题、三代演进
2. [仓库结构](/chapters/02-repo-structure) — 目录布局、依赖关系、文件职责

## 第二部分：核心抽象

3. [视觉编码解耦](/chapters/03-decoupled-encoding) — 核心创新：理解与生成使用独立视觉编码器
4. [视觉编码器](/chapters/04-vision-encoders) — SigLIP ViT 与 CLIP 编码器实现细节
5. [投影与对齐](/chapters/05-projector) — MlpProjector 四种投影策略
6. [VQ 图像分词器](/chapters/06-vq-tokenizer) — VectorQuantizer、编码器、解码器完整拆解

## 第三部分：执行引擎

7. [语言模型集成](/chapters/07-language-model) — LLaMA 骨干与多模态 token 统一嵌入
8. [输入处理与掩码](/chapters/08-processing) — VLChatProcessor 的 token 化与批处理策略
9. [理解前向传播](/chapters/09-forward-understanding) — 图文嵌入融合的完整数据流
10. [生成前向传播](/chapters/10-forward-generation) — 自回归图像 token 生成与 CFG 引导

## 第四部分：JanusFlow

11. [Rectified Flow 架构](/chapters/11-janusflow) — JanusFlow 变体的模型配置与前向路径
12. [UViT 扩散模型](/chapters/12-uvit) — ShallowUViT 编码器/解码器与 ConvNeXt 块

## 第五部分：推理与训练

13. [推理管线](/chapters/13-inference) — 理解推理与生成推理的完整流程
14. [训练策略](/chapters/14-training) — 多阶段训练、损失函数与数据策略

## 附录

- [附录 A - 推荐阅读路径](/chapters/appendix-a-reading-path)
- [附录 B - 核心类型速查](/chapters/appendix-b-type-reference)
- [附录 C - 名词解释](/chapters/appendix-c-glossary)
