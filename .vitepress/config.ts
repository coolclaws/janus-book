import { defineConfig } from 'vitepress'

export default defineConfig({
  title: 'Janus 源码解析',
  description: 'DeepSeek 统一多模态框架，理解与生成解耦架构',
  lang: 'zh-CN',
  base: '/',

  head: [
    ['link', { rel: 'icon', type: 'image/svg+xml', href: '/favicon.svg' }],
  ],

  themeConfig: {
    logo: { src: '/logo.png', alt: 'Janus' },
    nav: [
      { text: '开始阅读', link: '/chapters/01-overview' },
      { text: '目录', link: '/contents' },
      { text: 'GitHub', link: 'https://github.com/coolclaws/janus-book' },
    ],
    sidebar: [
      {
        text: '第一部分：宏观认知',
        items: [
          { text: '01 - 项目概览', link: '/chapters/01-overview' },
          { text: '02 - 仓库结构', link: '/chapters/02-repo-structure' },
        ],
      },
      {
        text: '第二部分：核心抽象',
        items: [
          { text: '03 - 视觉编码解耦', link: '/chapters/03-decoupled-encoding' },
          { text: '04 - 视觉编码器', link: '/chapters/04-vision-encoders' },
          { text: '05 - 投影与对齐', link: '/chapters/05-projector' },
          { text: '06 - VQ 图像分词器', link: '/chapters/06-vq-tokenizer' },
        ],
      },
      {
        text: '第三部分：执行引擎',
        items: [
          { text: '07 - 语言模型集成', link: '/chapters/07-language-model' },
          { text: '08 - 输入处理与掩码', link: '/chapters/08-processing' },
          { text: '09 - 理解前向传播', link: '/chapters/09-forward-understanding' },
          { text: '10 - 生成前向传播', link: '/chapters/10-forward-generation' },
        ],
      },
      {
        text: '第四部分：JanusFlow',
        items: [
          { text: '11 - Rectified Flow 架构', link: '/chapters/11-janusflow' },
          { text: '12 - UViT 扩散模型', link: '/chapters/12-uvit' },
        ],
      },
      {
        text: '第五部分：推理与训练',
        items: [
          { text: '13 - 推理管线', link: '/chapters/13-inference' },
          { text: '14 - 训练策略', link: '/chapters/14-training' },
        ],
      },
      {
        text: '附录',
        items: [
          { text: '附录 A - 推荐阅读路径', link: '/chapters/appendix-a-reading-path' },
          { text: '附录 B - 核心类型速查', link: '/chapters/appendix-b-type-reference' },
          { text: '附录 C - 名词解释', link: '/chapters/appendix-c-glossary' },
        ],
      },
    ],
    outline: { level: [2, 3], label: '本页目录' },
    search: { provider: 'local' },
    footer: {
      message: '基于 MIT 协议发布',
      copyright: 'Copyright © 2025-present',
    },
  },

  markdown: { lineNumbers: true },
})
