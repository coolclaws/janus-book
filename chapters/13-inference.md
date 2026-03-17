## 第十三章：推理管线

> 理解了模型的各个组件之后，本章将它们串联起来，完整呈现 Janus 系列的三条推理管线：理解推理、VQ 生成推理和 JanusFlow 生成推理。每条管线都有自己独特的数据流模式，但共享同一个核心理念——让 LLM 成为连接视觉和语言的中枢。

### 理解推理管线

理解推理是最直观的路径：给定图像和问题，输出文本回答。完整流程如下：

```python
# 文件: inference.py L27-34
model_path = "deepseek-ai/Janus-1.3B"
vl_chat_processor: VLChatProcessor = VLChatProcessor.from_pretrained(model_path)
tokenizer = vl_chat_processor.tokenizer
vl_gpt: MultiModalityCausalLM = AutoModelForCausalLM.from_pretrained(
    model_path, trust_remote_code=True
)
vl_gpt = vl_gpt.to(torch.bfloat16).cuda().eval()
```

**第一步：加载模型和处理器**。`VLChatProcessor.from_pretrained()` 会自动加载 tokenizer 和 image_processor 的配置。`trust_remote_code=True` 是因为 Janus 使用了自定义的模型类，HuggingFace 需要信任远程代码才能正确实例化。注意模型被转换为 `bfloat16` 精度——这是推理时的标准做法，内存减半且精度损失可忽略。

**第二步：构建对话并预处理**。

```python
# 文件: inference.py L47-49
pil_images = load_pil_images(conversation)
prepare_inputs = vl_chat_processor(
    conversations=conversation, images=pil_images, force_batchify=True
).to(vl_gpt.device)
```

`load_pil_images()` 根据对话中的图像路径加载 PIL 图像。处理器将对话格式化为 SFT 模板，插入图像 token，预处理像素值，最后通过 `batchify()` 构建 batch 张量。`force_batchify=True` 确保即使只有一条数据也会被包装成 batch 格式。

**第三步：embedding 融合与生成**。

```python
# 文件: inference.py L52-64
inputs_embeds = vl_gpt.prepare_inputs_embeds(**prepare_inputs)
outputs = vl_gpt.language_model.generate(
    inputs_embeds=inputs_embeds,
    attention_mask=prepare_inputs.attention_mask,
    pad_token_id=tokenizer.eos_token_id,
    bos_token_id=tokenizer.bos_token_id,
    eos_token_id=tokenizer.eos_token_id,
    max_new_tokens=512,
    do_sample=False,
    use_cache=True,
)
```

这里直接调用 HuggingFace 的 `generate()` 方法，传入融合后的 `inputs_embeds` 而非 `input_ids`。`do_sample=False` 使用贪心解码，保证输出的确定性。这是理解任务的常见设置——我们希望模型给出最可能的答案，而非随机采样。

### VQ 生成推理管线

生成推理不能使用 HuggingFace 的 `generate()`，因为它需要自定义的 CFG 逻辑和 VQ 解码。

```python
# 文件: generation_inference.py L46-51
sft_format = vl_chat_processor.apply_sft_template_for_multi_turn_prompts(
    conversations=conversation,
    sft_format=vl_chat_processor.sft_format,
    system_prompt="",
)
prompt = sft_format + vl_chat_processor.image_start_tag
```

**Prompt 构造的关键细节**：生成推理不使用 system prompt（空字符串），并且在格式化文本末尾拼接 `<begin_of_image>` 标签。这个标签告诉模型"从这里开始生成图像 token"。注意这里**没有调用 `process_one()`**，而是手动格式化 prompt——因为生成场景不需要图像预处理，也不需要插入图像占位符。

**CFG batch 构建与自回归循环**已在第十章详细分析。这里强调管线层面的要点：整个过程需要 576 步 LLM forward pass，每步只产生一个 token。KV cache 将之前的计算结果缓存起来，使得每步只需要处理长度为 1 的输入序列。

**VQ 解码阶段**：

```python
# 文件: generation_inference.py L98-99
dec = mmgpt.gen_vision_model.decode_code(
    generated_tokens.to(dtype=torch.int),
    shape=[parallel_size, 8, img_size//patch_size, img_size//patch_size]
)
```

576 个 token 被重排为 `[16, 8, 24, 24]` 的形状，其中 16 是并行生成数，8 是 codebook embedding 维度，24x24 是空间分辨率。VQ 解码器将这些离散 code 还原为 384x384 的 RGB 图像。

### JanusFlow 生成推理管线

JanusFlow 的生成管线与 VQ 版本有着本质区别——它使用 ODE 求解器替代自回归循环。

```python
# 文件: README.md（JanusFlow 生成示例）
z = torch.randn((batchsize, 4, 48, 48), dtype=torch.bfloat16).cuda()
dt = 1.0 / num_inference_steps
```

**起点是高斯噪声**：`z` 的形状 `[batchsize, 4, 48, 48]` 对应 SDXL VAE 的 latent 空间（4 通道，384/8=48 的空间分辨率）。

**ODE 求解循环**是核心：

```python
for step in range(num_inference_steps):
    z_input = torch.cat([z, z], dim=0)  # CFG 复制
    t = step / num_inference_steps * 1000.
    t = torch.tensor([t] * z_input.shape[0]).to(dt)
    z_enc = vl_gpt.vision_gen_enc_model(z_input, t)
    z_emb, t_emb, hs = z_enc[0], z_enc[1], z_enc[2]
    z_emb = z_emb.view(z_emb.shape[0], z_emb.shape[1], -1).permute(0, 2, 1)
    z_emb = vl_gpt.vision_gen_enc_aligner(z_emb)
    llm_emb = torch.cat([inputs_embeds, t_emb.unsqueeze(1), z_emb], dim=1)
```

每一步的数据流：当前带噪 latent `z` → ShallowUViTEncoder 编码（注入时间步）→ aligner 投影到 LLM 维度 → 与文本 embedding 和时间步 embedding 拼接 → 送入 LLM。

LLM 的输出再经过逆变换回到像素空间：

```python
hidden_states = vl_gpt.vision_gen_dec_aligner(
    vl_gpt.vision_gen_dec_aligner_norm(hidden_states[:, -576:, :])
)
hidden_states = hidden_states.reshape(z_emb.shape[0], 24, 24, 768).permute(0, 3, 1, 2)
v = vl_gpt.vision_gen_dec_model(hidden_states, hs, t_emb)
```

`hidden_states[:, -576:]` 提取序列末尾的 576 个位置（对应图像 patch），经过 RMSNorm + Linear 投影到 768 维，重排为 24x24 的空间布局后送入 ShallowUViTDecoder。解码器输出的 `v` 是速度场。

**CFG 与 ODE 积分**：

```python
v_cond, v_uncond = torch.chunk(v, 2)
v = cfg_weight * v_cond - (cfg_weight - 1.) * v_uncond
z = z + dt * v
```

JanusFlow 的 CFG 作用在速度场 `v` 上，而非 logits 上。欧拉积分 `z = z + dt * v` 沿速度场方向推进一步。30 步后，`z` 从纯噪声演化为干净的 latent 表示。

**最终解码使用外部 VAE**：

```python
decoded_image = vae.decode(z / vae.config.scaling_factor).sample
```

JanusFlow 使用 SDXL 的 VAE 而非自训练的 VQ 模型。这是一个务实的选择——SDXL VAE 的重建质量极高，直接复用避免了训练 VAE 的额外开销。

### 三条管线的对比

理解管线最简洁：一次 `prepare_inputs_embeds()` + 一次 `generate()`。VQ 生成管线需要 576 步自回归循环，但每步计算量很小（利用 KV cache）。JanusFlow 生成管线需要 30 步 ODE 求解，但每步需要完整的 UViT 编码/解码 + LLM forward（虽然也用 KV cache，但需要在第一步之后重新传入 578 个 token 的 embedding）。

从延迟角度看，VQ 生成的总步数更多（576 vs 30），但每步更轻量。JanusFlow 每步更重，但总步数少。在实际硬件上，JanusFlow 通常有更低的端到端延迟，因为 30 步的 ODE 求解可以在几秒内完成。

### 本章小结

Janus 系列有三条推理管线：理解管线通过 embedding 融合后调用 HuggingFace 标准生成 API；VQ 生成管线用自定义的 576 步自回归循环配合 CFG 和 VQ 解码；JanusFlow 生成管线用 30 步 ODE 求解循环配合 UViT 编解码和 SDXL VAE。三条管线共享同一个 LLM backbone，但在 LLM 的使用方式上各不相同——理解管线让 LLM 做文本生成，VQ 管线让 LLM 做离散图像 token 预测，JanusFlow 管线让 LLM 做连续速度场推理。
