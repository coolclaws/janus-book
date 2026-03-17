---
layout: home

hero:
  name: Janus 源码解析
  text: DeepSeek 统一多模态框架
  tagline: 理解与生成解耦架构，一个 Transformer 同时看图和画图
  actions:
    - theme: brand
      text: 开始阅读
      link: /chapters/01-overview
    - theme: alt
      text: 完整目录
      link: /contents
    - theme: alt
      text: GitHub
      link: https://github.com/deepseek-ai/Janus

features:
  - icon:
      src: /icons/architecture.svg
    title: 统一架构
    details: 单一 Transformer 骨干同时支持多模态理解与视觉生成，避免多模型拼接的工程复杂度
  - icon:
      src: /icons/decouple.svg
    title: 视觉编码解耦
    details: 理解用 SigLIP ViT 提取高层语义，生成用 VQ 分词器压缩为离散 token，各取所长
  - icon:
      src: /icons/generation.svg
    title: 自回归图像生成
    details: 将图像量化为 576 个离散 token，复用语言模型的 next-token prediction 范式生成图片
  - icon:
      src: /icons/flow.svg
    title: JanusFlow 扩展
    details: 用 Rectified Flow 替代 VQ 离散化，在连续潜空间中做 ODE 去噪，生成质量更高
---
