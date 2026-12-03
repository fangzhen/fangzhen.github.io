---
layout: post
title: Wan2.2-T2V-A14B 的模型架构与双专家视频生成
tags: wan diffusion dit video 深度学习
date: 2026-12-01
featured: false
invisible: true
---

* TOC
{:toc}

Wan2.2-T2V-A14B 是通义万相（Wan）开源的文生视频（Text-to-Video）扩散模型系统，支持 480P 与 720P 两种分辨率的 16 FPS 视频生成。模型采用时间步级混合专家（Mixture-of-Experts, MoE）架构，由高噪声专家与低噪声专家两个结构完全对称、参数量各为 14.29B 的三维扩散 Transformer 组成：整个系统总参数量为 **34.385B**（双 DiT 专家合计 **28.577B**，UMT5-XXL 文本编码器 **5.681B**，因果 3D VAE **0.127B**），单次去噪步仅激活其中一个 14.29B 专家网络。

本文假定读者已熟悉 Rectified Flow、潜空间去噪与无分类器引导（CFG）的通用原理，直接进入 **Wan2.2-T2V-A14B** 的模型结构与前向计算链。第一章给出全局计算地图、三阶段执行频次与贯穿全文的 81 帧 720P 样例；随后三章沿“循环前准备 → 40 步采样外循环 → 单步 14.29B 专家网络”的嵌套顺序依次拆解文本条件编码与因果 3D VAE（第二章）、反向流匹配极性与 SNR 双专家路由外循环（第三章）、以及 `WanTransformer3DModel` 的内部算子与精确参数构成（第四章）；第五章汇总全链路张量形状速查表、请求级可配参数边界（去噪步数与视频时长）、Wan2.2-T2V-A14B 与 MiniMax-H3 的架构对照以及 Wan2.2 产品家族的系统边界。

本文主口径以 Hugging Face Diffusers 官方标准推理路径（`WanPipeline`、`WanTransformer3DModel`、`AutoencoderKLWan`、`UMT5EncoderModel`、`UniPCMultistepScheduler`）及发布仓库 `Wan-AI/Wan2.2-T2V-A14B-Diffusers` 的配置与权重为准，并在调度参数与求解器章节显式注明 `vllm-omni` 与官方 `Wan-Video/Wan2.2` 仓库的配置差异。分布式并行切分（FSDP、Ulysses SP）、权重卸载、量化与推理加速缓存属于部署工程范畴，不在本文讨论范围内；内部训练数据配比、美学标注流水线与损失采样分布未在仓库完整公开，正文严格区分已验证源码/配置事实与公式推导结论。

## 一、Wan2.2-T2V-A14B 整体架构与计算地图

### 1. 全局组件与三阶段执行频次

`Wan2.2-T2V-A14B-Diffusers` 的 `model_index.json` 定义了 `WanPipeline` 的六大推理组件：`tokenizer`（`T5TokenizerFast`）、`text_encoder`（`UMT5EncoderModel`）、`transformer`（高噪声专家，`WanTransformer3DModel`）、`transformer_2`（低噪声专家，`WanTransformer3DModel`）、`scheduler`（`UniPCMultistepScheduler`）与 `vae`（`AutoencoderKLWan`），并通过顶层配置 `boundary_ratio = 0.875` 控制双专家的切换阈值。

与所有潜空间视频扩散系统一致，单次 T2V 请求的计算分为**循环前一次编码、去噪主循环迭代、循环后一次解码**三个阶段：

```d2
direction: down

stage1: "阶段一 · 循环前准备与文本条件编码（每请求执行 1 次）" {
  class: group
  label.near: top-center
  grid-columns: 2
  horizontal-gap: 24

  umt5: "第二章 · UMT5-XXL 文本编码（5.681B, BF16）\nT5TokenizerFast 清洗分词 → 24 层编码\n有效切片后右侧零填充 → c_pos, c_neg: (512, 4096)" {
    class: endpoint
  }

  init_z: "初始高斯潜变量与目标规格\n输入 (F, H, W) → z_0 ~ N(0, I)\n(16, T_l, H_l, W_l)（81 帧 720P 为 21×90×160）" {
    class: endpoint
  }
}

stage2: "阶段二 · 40 步双专家去噪外循环（第三章调度 + 第四章专家，共 80 次 DiT 前向）" {
  class: group
  label.near: top-center
  grid-columns: 1
  vertical-gap: 76

  ctrl: "第三章 · 外循环控制：反向流调度、SNR 硬路由与 UniPC-2（bh2）求解" {
    class: rank
    label.near: top-center
    body: |md
      - 步前初始化：偏移噪声表 σ_k（t_k = floor(1000·σ_k) ∈ [999 → 0]），路由阈值 t_boundary = 875
      - 每步迭代（40 步）：按 t_k 路由专家，双路 CFG 合成 v_cfg，经 UniC / UniP 更新 z_k → z_{k+1}
    |
  }

  experts: "第四章 · 双对称 14.288B 专家网络（WanTransformer3DModel，每步仅激活其一，BF16）" {
    class: stage
    label.near: top-center
    grid-columns: 2
    horizontal-gap: 24

    high: "高噪声专家 transformer（14.288B）\n路由区间：t_k ≥ 875（SNR ≤ 1/49）\n显式 CFG 强度 w_1 = 4.0 · 确定全局构图与运动" {
      class: endpoint
    }

    low: "低噪声专家 transformer_2（14.288B）\n路由区间：t_k < 875（SNR > 1/49）\n显式 CFG 强度 w_2 = 3.0 · 精修纹理与光影细节" {
      class: endpoint
    }
  }

  ctrl <-> experts: "↓ 每步 2 路送入：(z_k, t_k, c_pos / c_neg)\n↑ 返回预测速度 v_pos, v_neg → CFG 合成与 UniPC 更新" {
    class: edge-label
  }
}

stage3: "阶段三 · 循环后因果流式解码（第二章出口，每请求执行 1 次，FP32）" {
  class: group
  label.near: top-center
  direction: right

  denorm: "通道反标准化与前投影\nz = z_hat · std + mean\n+ post_quant_conv (16→16)" {
    class: endpoint
  }

  vae_dec: "AutoencoderKLWan Decoder（73.30M）\n逐潜帧因果解码（CACHE_T = 2）\n首帧输出 1 帧，后续每潜帧输出 4 帧" {
    class: endpoint
  }

  video: "最终 RGB 视频输出\nclamp 至 [-1, 1]\n(3, F, H, W) @ 16 FPS" {
    class: endpoint
  }

  denorm -> vae_dec -> video
}

stage1 -> stage2: "正/负向定长文本嵌入 c_pos, c_neg (512, 4096) 与初始纯噪潜变量 z_0" {
  class: edge-label
}
stage2 -> stage3: "k = 40 终端干净潜变量 z_40: (16, T_l, H_l, W_l)" {
  class: edge-label
}
```

三个阶段的计算形态与精度策略差异显著：

| 阶段 | 核心组件 | 单请求执行次数 | 默认推理精度 | 计算瓶颈特征 |
| --- | --- | --- | --- | --- |
| 阶段一：文本编码 | `UMT5EncoderModel` | $$1$$ 次（正负提示共 $$2$$ 条序列） | BF16 | 短序列（最大 512 token），延时占比极小 |
| 阶段二：潜空间去噪 | `transformer` / `transformer_2` + `UniPCMultistepScheduler` | $$N=40$$ 步 $$\times 2$$ 路 CFG $$= 80$$ 次 DiT 前向 | BF16（时间调制与 LayerNorm 保持 FP32） | 绝对算力主体；每步仅运行 1 个 14.29B 专家 |
| 阶段三：视频解码 | `AutoencoderKLWan`（仅 Decoder） | $$1$$ 次（内部逐潜帧循环 $$T_l$$ 次） | FP32（官方 README 明确指定） | 3D 因果卷积显存密集，通过逐帧流式缓存控制峰值显存 |

在标准 T2V 路径中，`AutoencoderKLWan` 的编码器（Encoder）全程处于休眠状态，只在图像/视频条件输入任务（如 I2V、V2V）或 VAE 训练重建时启用；所有 34.385B 权重虽然共同构成完整发布包，但在单步去噪算力上仅对应一个 14.288B 稠密专家的计算量。

### 2. 全文符号约定与 81 帧 720P 贯穿样例

为便于在各章节间核对维度变化，下文省略批量维度 $$B$$（默认 $$B=1$$，正负 CFG 逐路前向或拼批前向均为独立样本），统一使用以下符号：

- 原始像素视频维度：通道 $$C_{\mathrm{rgb}} = 3$$，总帧数 $$F$$（满足 $$F = 4k + 1$$），空间高宽 $$(H, W)$$（需为 $$16$$ 的整数倍，由 VAE $$8\times$$ 空间下采样与 DiT $$2\times$$ patch 步幅共同决定）。
- 潜空间维度：通道 $$C_z = 16$$，潜帧数 $$T_l = (F - 1)/4 + 1$$，潜空间高宽 $$H_l = H/8$$、$$W_l = W/8$$。
- DiT patch 网格与序列维度：patch 核尺寸 $$(p_t, p_h, p_w) = (1, 2, 2)$$，网格尺寸 $$T_p = T_l$$、$$H_p = H_l/2$$、$$W_p = W_l/2$$，视频视觉 token 总数 $$N_v = T_p \cdot H_p \cdot W_p$$，隐藏维度 $$d = 5120$$。
- 文本条件维度：固定长度 $$L_{\mathrm{txt}} = 512$$，UMT5 原始宽度 $$d_{\mathrm{txt}} = 4096$$，经 DiT 内部投影后变为 $$d = 5120$$。
- 调度变量：步数 $$N = 40$$，步索引 $$k \in \{0, 1, \dots, 39\}$$，噪声水平 $$\sigma_k \in (0, 1)$$（终端 $$\sigma_{40} = 0$$），离散时间步 $$t_k = \lfloor 1000\,\sigma_k \rfloor$$，信噪比 $$\mathrm{SNR}(\sigma) = ((1-\sigma)/\sigma)^2$$，对数信噪比 $$\lambda(\sigma) = \ln((1-\sigma)/\sigma)$$。

全文采用官方 Diffusers 示例中的标准 720P 配置作为贯穿样例：**$$F = 81$$ 帧、$$H = 720$$、$$W = 1280$$、帧率 $$16\ \mathrm{FPS}$$（时长 $$5.0625\ \mathrm{s}$$）、$$N = 40$$ 步、`guidance_scale = 4.0`、`guidance_scale_2 = 3.0`**。该样例下关键张量的尺寸演化如下：

1. **像素视频**：$$(3, 81, 720, 1280)$$，共计 $$223{,}948{,}800$$ 个像素通道标量。
2. **VAE 潜变量（$$4\times 8\times 8$$ 压缩）**：$$T_l = (81-1)/4 + 1 = 21$$，$$H_l = 720/8 = 90$$，$$W_l = 1280/8 = 160$$，潜张量形状 $$(16, 21, 90, 160)$$，共 $$4{,}838{,}400$$ 个标量（相对像素空间标量数压缩约 $$46.29\times$$）。
3. **DiT 视觉序列（$$(1,2,2)$$ patchify）**：$$T_p = 21$$，$$H_p = 45$$，$$W_p = 80$$，视频 token 总数 $$N_v = 21 \times 45 \times 80 = 75{,}600$$，送入 40 层 Transformer 的主干张量形状为 $$(75{,}600, 5120)$$。
4. **文本条件序列**：UMT5 输出固定形状 $$(512, 4096)$$，进入 DiT 经两层 MLP 投影为 $$(512, 5120)$$，在交叉注意力中作为全体 40 层的共享键/值上下文。

## 二、文本条件编码与因果 3D VAE

在进入去噪循环之前，自然语言提示词先由 UMT5-XXL 转换为定长语义表征；去噪结束后，干净潜变量再由因果 3D VAE 逐帧还原为像素视频。两者均属于外围编解码器，其接口约定直接决定了 DiT 主干的输入格式与时间步结构。

### 1. UMT5-XXL 文本编码器与右侧零填充约定

Wan2.2-T2V-A14B 沿用多语言编码器 **`UMT5EncoderModel`**（架构对应 `google/umt5-xxl` 的编码器部分），支持中英文双语及混合提示词输入。核对 `text_encoder/config.json` 与权重字节数（BF16 权重总计 `11,361,820,672` 字节），模型精确参数量为 **`5,680,910,336`（5.681B）**：

| 模块 | 配置尺寸 | 参数量 | 占比 | 结构说明 |
| --- | --- | --- | --- | --- |
| 词嵌入表 `shared.weight` | $$256{,}384 \times 4096$$ | $$1{,}050{,}148{,}864$$ | $$18.49\%$$ | SentencePiece 多语言大词表（T5TokenizerFast） |
| 24 层编码器 `block.0..23` | $$d_{\mathrm{model}}=4096,\ H=64,\ d_{\mathrm{kv}}=64,\ d_{\mathrm{ff}}=10240$$ | $$4{,}630{,}757{,}376$$ | $$81.51\%$$ | Gated-GELU（`wi_0, wi_1, wo` 三矩阵）；**全 24 层均含独立相对位置偏置**（$$32 \times 64$$） |
| 末层 `final_layer_norm` | $$4096$$ | $$4{,}096$$ | $$0.00\%$$ | RMSNorm（$$\epsilon = 10^{-6}$$，无偏置） |
| **UMT5 编码器总计** | — | **$$5{,}680{,}910{,}336$$** | **$$100.00\%$$** | 与 `model.safetensors.index.json` 字节数逐字节一致 |

与经典 T5 仅在第 0 层保存 `relative_attention_bias` 并在深层共享不同，UMT5 在全部 24 层编码块内各自维护独立的 $$32$$ 桶（最大距离 $$128$$）相对位置偏置参数，因此每层多出 $$32 \times 64 = 2{,}048$$ 个参数。

`WanPipeline._get_t5_prompt_embeds` 对原始提示词执行四步确定性预处理：

1. **文本规范化（`prompt_clean`）**：依次调用 `ftfy.fix_text`、两次 `html.unescape` 并将连续空白折叠为单空格。
2. **定长分词与编码**：`T5TokenizerFast` 以 `padding="max_length"`、`max_length=512`、`truncation=True` 生成 `input_ids` 与 `attention_mask`，送入 `UMT5EncoderModel` 提取最后一层隐藏状态 `last_hidden_state (512, 4096)`。
3. **有效切片与右侧显式零填充**：按有效长度 $$L_{\mathrm{valid}} = \sum \mathrm{attention_mask}$$ 截取有效语义向量 `u[:L_valid]`，随后在右侧直接拼接全零张量 `zeros(512 - L_valid, 4096)`，而非保留 UMT5 对 `<pad>` token 输出的非零隐状态。
4. **负向提示同构编码**：当启用 CFG（`guidance_scale > 1.0`）时，对 `negative_prompt`（默认空字符串 `""`，官方 README 推理脚本常用一段针对画质畸变与静态画面的中文负面词）执行完全相同的编码与零填充流程，得到 `negative_prompt_embeds (512, 4096)`。

右侧显式零填充带来一个简洁的下游约定：**进入 DiT 的交叉注意力不再传递 `attention_mask`**。文本张量经过 `text_embedder`（含偏置的两层 MLP）后保持定长 $$(512, 5120)$$，全 512 个槽位统一参与无掩码的 Scaled Dot-Product Attention，零填充槽位在经过偏置项后充当可学习的软汇聚位置（soft sink），避免在长视频交叉注意力上构造稀疏掩码矩阵。

### 2. 因果 3D VAE（`AutoencoderKLWan`）结构与参数分布

Wan2.2-T2V-A14B 复用 Wan2.1 系列的因果 3D 变分自编码器 **`AutoencoderKLWan`**（总压缩倍率 $$4 \times 8 \times 8$$，潜通道 $$z_{\mathrm{dim}} = 16$$；后文第五章将对比 TI2V-5B 所用的 $$4 \times 16 \times 16$$ Wan2.2-VAE）。根据 `vae/config.json`，其核心超参为 `base_dim=96`、`dim_mult=[1, 2, 4, 4]`、`num_res_blocks=2`、`temperal_downsample=[false, true, true]`（解码器逆序为 `temperal_upsample=[true, true, false]`）、`attn_scales=[]`、`is_residual=false`。

网络全部采用三维卷积与无全局同步的通道归一化 **`WanRMS_norm`**（沿通道维作 L2 归一化后乘以 $$\sqrt{C}\cdot \gamma$$，半精度输入下自动升至 FP32 计算）。精确核算全网每个卷积、残差块与中段注意力的权重，**`AutoencoderKLWan` 总参数量为 `126,892,531`（0.127B）**（FP32 下权重载荷 $$507{,}570{,}124$$ 字节，与仓库 `diffusion_pytorch_model.safetensors` 文件大小 $$507{,}591{,}892$$ 字节相差精确 $$21{,}768$$ 字节 safetensors 文件头）：

| 子模块 | 层级结构与通道变化 | 空间 / 时间倍率 | 参数量 | 说明 |
| --- | --- | --- | --- | --- |
| Encoder（T2V 推理休眠） | `conv_in(3→96)` → 4 级 Down（每级 2 个 ResBlock：`96, 192, 384, 384`）→ `Mid(384)` → `conv_out(384→32)` | 下采样 $$T/4,\ H/8,\ W/8$$ | $$53{,}595{,}872$$ | 仅第 1、2 级下采样时间；输出 $$16$$ 通道均值 + $$16$$ 通道对数方差 |
| `quant_conv` | `WanCausalConv3d(32→32, k=1)` | $$1\times$$ | $$1{,}056$$ | 编码后潜分布线性映射 |
| `post_quant_conv` | `WanCausalConv3d(16→16, k=1)` | $$1\times$$ | $$272$$ | **T2V 解码入口**，在逐帧解码循环前一次性执行 |
| Decoder `conv_in` + `Mid` | `conv_in(16→384)` → 2 个 ResBlock(384) + 1 个单头空间自注意 `WanAttentionBlock(384)` | $$1\times$$ | $$16{,}526{,}592$$ | 自注意仅在 $$(H_l, W_l)$$ 帧内逐帧计算，不跨时间轴混合 |
| Decoder `UpBlock 0` | 3 个 ResBlock(`384→384`) + `upsample3d`（`time_conv 384→768` + 空间 `Conv2d 384→192`） | $$T\times 2,\ HW\times 2$$ | $$28{,}510{,}656$$ | Wan2.1-VAE 特征：上采样模块同时将输出通道减半 |
| Decoder `UpBlock 1` | 3 个 ResBlock(`192→384`) + `upsample3d`（`time_conv 384→768` + 空间 `Conv2d 384→192`） | $$T\times 2,\ HW\times 2$$ | $$22{,}514{,}496$$ | 第 1 个 ResBlock 含 $$1\times 1\times 1$$ 通道对齐快捷分支 |
| Decoder `UpBlock 2` | 3 个 ResBlock(`192→192`) + `upsample2d`（空间 `Conv2d 192→96`） | $$T\times 1,\ HW\times 2$$ | $$4{,}482{,}912$$ | 仅执行空间 $$2\times$$ 最近邻插值与 2D 卷积 |
| Decoder `UpBlock 3` + Head | 3 个 ResBlock(`96→96`) → `WanRMS_norm(96)` → `SiLU` → `conv_out(96→3)` | $$1\times$$ | $$1{,}260{,}675$$ | 输出 RGB 像素，经 `clamp(-1, 1)` 完成重建 |
| **VAE 总计** | Encoder `53.60M` + Quant `1.3K` + **Decoder `73.30M`** | **$$4\times 8\times 8$$** | **$$126{,}892{,}531$$** | 解码器每级 3 个 ResBlock（`num_res_blocks + 1`），参数量大于编码器 |

表中有两处容易忽略的实现细节：第一，解码器每个 `WanUpBlock` 包含 `num_res_blocks + 1 = 3` 个残差块（编码器每级为 2 个），且 `WanResample` 上采样同时把通道数减半（`384→192`、`192→96`），因此 `UpBlock 1` 的入口通道是 $$192$$ 而非 $$384$$，由首残差块升回 $$384$$；第二，解码器中段唯一的自注意力 `WanAttentionBlock` 以 $$1\times 1$$ 二维卷积实现单头 QKV 投影，只在单帧空间网格 $$(90 \times 160 = 14{,}400)$$ 内部执行注意力，确保时间维度完全由因果卷积掌控。

### 3. 因果卷积与 `CACHE_T = 2` 流式解码机制

`AutoencoderKLWan` 采用**首帧独立、后续每 4 帧成组（$$1 + 4 + 4 + \cdots$$）**的因果时间映射，使单个模型可以同时兼容静态图像（$$F=1 \leftrightarrow T_l=1$$）与任意满足 $$F = 4k+1$$ 的视频序列。

因果约束由 `WanCausalConv3d` 强制保证：对于时间卷积核宽 $$k_t = 3$$、对称填充 $$p_t = 1$$ 的三维卷积，算子将时间维填充重写为**纯左侧填充** `(pw, pw, ph, ph, 2*pt, 0)`，右侧填充恒为 $$0$$，从结构上杜绝未来帧特征向当前帧泄露。

在 T2V 推理阶段，为了避免一次性对整段 $$(3, 81, 720, 1280)$$ 高分辨率特征执行 3D 卷积造成显存爆炸，`WanPipeline` 与 `AutoencoderKLWan._decode` 执行如下流式解码流程：

1. **逐通道反标准化与前投影**：利用 `vae/config.json` 中记录的 16 通道均值 $$\mu_c$$ 与标准差 $$\sigma_c$$（`latents_mean`、`latents_std`），将去噪得到的标准化潜变量 $$\hat z$$ 还原为 $$z = \hat z \odot \sigma_c + \mu_c$$，并经 `post_quant_conv` 映射（形状维持 $$(16, 21, 90, 160)$$）。
2. **逐潜帧推进与滚动缓存（`CACHE_T = 2`）**：解码器初始化长度为 32 的特征缓存列表 `feat_cache`（解码器共 33 个 `WanCausalConv3d`，其中 `UpBlock 1` 的 $$1\times 1\times 1$$ 通道捷径无时间核宽、不需要缓存，其余 32 个 $$k_t=3$$ 卷积各占 1 个滚动槽位）。随后循环 $$i = 0, 1, \dots, T_l - 1$$，每次仅切出 **1 个潜帧** `x[:, :, i:i+1]` 送入解码器。
3. **首帧特判（`"Rep"` 标记）与常规时间翻倍**：
   - 当 $$i = 0$$（`first_chunk=True`）时，各因果卷积左侧补零；`UpBlock 0` 与 `UpBlock 1` 的 `upsample3d` 将缓存标记置为 `"Rep"`，**跳过时间维 $$2\times$$ 扩张**，仅做空间 $$8\times$$ 上采样，输出 **1 帧** RGB 图像 $$F_0$$。
   - 当 $$i \ge 1$$ 时，每个因果卷积在计算前将上一轮保留的末 `CACHE_T = 2` 帧特征拼接至当前切片左侧，同时更新滚动缓存；两个 `upsample3d` 依次通过 `time_conv (384→768)` 将通道折半重排到时间维，完成 $$1 \to 2 \to 4$$ 两次时间翻倍，每个潜帧输出 **4 帧** RGB 图像。
4. **拼接输出**：21 次迭代依次产出 $$1 + 20 \times 4 = 81$$ 帧，沿时间维拼接并截断至 $$[-1, 1]$$，得到最终 FP32 视频张量 $$(3, 81, 720, 1280)$$。

![AutoencoderKLWan 因果流式解码与 CACHE_T=2 特征缓存]({{ '/assets/static/wan2_2_t2v_a14b/vae_causal_cache.svg' | relative_url }})

由于每层缓存严格复现了整段视频做左侧填充时的历史感受野，这种逐潜帧流式解码在数学上与整段一次性前向等价（仅在浮点累加顺序上存在微弱数值差异），同时将解码峰值激活显存压降至单块 4 帧级别。

## 三、去噪外循环：反向流匹配、UniPC 求解与 SNR 双专家路由

进入 40 步去噪外循环后，Wan2.2-T2V-A14B 的核心设计集中在四个相互耦合的机制：**与常规正流方向相反的噪声-时间极性**、**带时间偏移的噪声表**、**基于信噪比阈值的双专家硬路由**，以及**二阶 `UniPCMultistepScheduler` 预测-校正更新与显式双路 CFG**。

### 1. 反向流匹配极性与速度场约定

Wan2.2 系列沿用 Flow Matching 直线插值路径，但**时间极性与速度符号与 MiniMax-H3 等正向流模型相反**——噪声水平直接充当时间坐标，采样从高时间步向零递减：

$$
z(\sigma) = (1 - \sigma)\, z_{\mathrm{clean}} + \sigma\, \varepsilon, \qquad \sigma \in [0, 1], \qquad \varepsilon \sim \mathcal{N}(0, I).
$$

在 $$\sigma = 1$$ 处潜变量为纯高斯噪声，$$\sigma = 0$$ 处为干净潜变量。沿 $$\sigma$$ 递增方向求导得到速度场（velocity）目标：

$$
v(\sigma) = \frac{\mathrm{d}z}{\mathrm{d}\sigma} = \varepsilon - z_{\mathrm{clean}}.
$$

送入 DiT 的离散时间步由噪声水平放大 1000 倍并向下取整得到：$$t = \lfloor 1000\,\sigma \rfloor \in [999 \to 0]$$。给定当前噪声潜变量 $$z_k$$ 与 DiT 预测的合成速度 $$v_k$$，单步直推干净潜变量估计 $$\hat z_{\mathrm{clean}}$$（对应调度器中 `predict_x0=True`、`prediction_type="flow_prediction"` 的 `convert_model_output` 公式）直接由直线关系解出：

$$
\hat z_{\mathrm{clean}}(z_k, v_k, \sigma_k) = z_k - \sigma_k\, v_k.
$$

在该线性插值下，潜变量的信号振幅为 $$\alpha(\sigma) = 1 - \sigma$$、噪声标准差为 $$\sigma$$，因此瞬时信噪比（SNR）与对数信噪比（log-SNR）分别为：

$$
\mathrm{SNR}(\sigma) = \left(\frac{1 - \sigma}{\sigma}\right)^2, \qquad \lambda(\sigma) = \ln\frac{1 - \sigma}{\sigma} = \frac{1}{2}\ln\mathrm{SNR}(\sigma).
$$

随着去噪推进，$$\sigma$$ 从 $$1$$ 降至 $$0$$，离散时间步 $$t$$ 从 $$999$$ 降至 $$0$$，$$\mathrm{SNR}$$ 与 $$\lambda$$ 均严格单调递增。

### 2. 时间偏移噪声表与 `boundary_ratio = 0.875` 双专家路由

视频潜变量的高维时空冗余使得高噪声阶段（$$\sigma$$ 接近 $$1$$）对全局构图与主体运动轨迹决定性极强。`UniPCMultistepScheduler.set_timesteps` 在 $$N=40$$ 步均匀基础网格 $$b_k = 1 - \frac{k}{N}(1 - 0.001)$$（$$k = 0, \dots, N-1$$）上施加有理分式时间偏移，并将终端噪声直接设为 $$0$$（`final_sigmas_type="zero"`）：

$$
\sigma_k = \frac{s\, b_k}{1 + (s - 1)\, b_k}, \qquad t_k = \lfloor 1000\,\sigma_k \rfloor, \qquad \sigma_N = 0.
$$

实现中存在一个关键的数值护栏：当首步 $$\lvert \sigma_0 - 1 \rvert < 10^{-6}$$ 时，调度器强制将 $$\sigma_0$$ 减去 $$10^{-6}$$（$$\sigma_0 = 0.999999$$），从而保证信号项 $$\alpha_0 = 1 - \sigma_0 = 10^{-6} > 0$$，避免首步计算对数信噪比 $$\lambda_0 = \ln(\alpha_0/\sigma_0)$$ 时发生 $$-\infty$$ 发散；同时向下取整使首步离散时间步为 $$t_0 = 999$$。

Wan2.2-T2V-A14B 的 MoE 路由发生在**外循环时间步粒度**，而非单层 Transformer 内部的 token 级门控。`model_index.json` 定义 `boundary_ratio = 0.875`，换算为离散切换阈值：

$$
t_{\mathrm{boundary}} = 0.875 \times 1000 = 875 \quad \Longleftrightarrow \quad \sigma = 0.875,\ \mathrm{SNR} = \left(\frac{1}{7}\right)^2 = \frac{1}{49} \approx 0.0204,\ \lambda = -\ln 7 \approx -1.946.
$$

> 注：官方 README 的方法介绍从定性角度将切换点表述为与信噪比单调对应的阈值步 $$t_{\mathrm{moe}}$$；在发布权重 `model_index.json` 与 `WanPipeline` 源码中，该阈值被精确固化为 `boundary_ratio = 0.875`（即 $$t_{\mathrm{boundary}} = 875$$）。

在每个采样步 $$k$$，`WanPipeline` 执行确定性二选一路由与双专家 CFG 绑定：
- **$$t_k \ge 875$$（高噪声阶段）**：激活 `transformer`（高噪声专家，负责全局布局、镜头运动与主体轮廓），引导强度取 `guidance_scale`（默认 $$w_1 = 4.0$$）。
- **$$t_k < 875$$（低噪声阶段）**：切换至 `transformer_2`（低噪声专家，负责高频纹理、光影细节与局部物理一致性），引导强度取 `guidance_scale_2`（默认 $$w_2 = 3.0$$）。

值得注意的是，时间偏移系数 `flow_shift` ($$s$$) 直接改变了两个专家分担的采样步数比例。下图精确绘制了 $$N = 40$$ 步下 Diffusers 权重默认配置（`flow_shift = 3.0`）、Diffusers 文档 720P 推荐值 / `vllm-omni` 默认值（`flow_shift = 5.0`）以及无偏移基准（$$s = 1.0$$）三条曲线相对于 `boundary_ratio = 0.875` 阈值线的位置关系：

![40 步 UniPC 时间偏移调度与 SNR 双专家路由阈值]({{ '/assets/static/wan2_2_t2v_a14b/moe_schedule_snr.svg' | relative_url }})

核对精确离散序列，40 步采样在两种主流 `flow_shift` 配置下的关键节点与专家切分如下表所示：

| 步索引 $$k$$ | 基础刻度 $$b_k$$ | `s = 3.0`（$$\sigma_k / t_k / \lambda_k$$） | `s = 3.0` 激活专家 | `s = 5.0`（$$\sigma_k / t_k / \lambda_k$$） | `s = 5.0` 激活专家 |
| --- | --- | --- | --- | --- | --- |
| $$0$$ | $$1.0000$$ | $$0.999999$$ / $$999$$ / $$-13.816$$ | High (`transformer`, $$w=4.0$$) | $$0.999999$$ / $$999$$ / $$-13.816$$ | High (`transformer`, $$w=4.0$$) |
| $$5$$ | $$0.8751$$ | $$0.954595$$ / $$954$$ / $$-3.046$$ | High | $$0.972253$$ / $$972$$ / $$-3.556$$ | High |
| $$10$$ | $$0.7502$$ | $$0.900120$$ / $$900$$ / $$-2.199$$ | High | $$0.937578$$ / $$937$$ / $$-2.709$$ | High |
| **$$12$$** | $$0.7003$$ | **$$0.875156$$ / $$875$$ / $$-1.947$$** | **High（末步）** | $$0.921156$$ / $$921$$ / $$-2.458$$ | High |
| **$$13$$** | $$0.6753$$ | **$$0.861879$$ / $$861$$ / $$-1.831$$** | **Low（首步，$$w=3.0$$）** | $$0.912281$$ / $$912$$ / $$-2.342$$ | High |
| **$$16$$** | $$0.6004$$ | $$0.818430$$ / $$818$$ / $$-1.506$$ | Low | **$$0.882526$$ / $$882$$ / $$-2.017$$** | **High（末步）** |
| **$$17$$** | $$0.5754$$ | $$0.802601$$ / $$802$$ / $$-1.403$$ | Low | **$$0.871407$$ / $$871$$ / $$-1.913$$** | **Low（首步，$$w=3.0$$）** |
| $$25$$ | $$0.3756$$ | $$0.643469$$ / $$643$$ / $$-0.590$$ | Low | $$0.750500$$ / $$750$$ / $$-1.101$$ | Low |
| $$35$$ | $$0.1259$$ | $$0.301678$$ / $$301$$ / $$+0.839$$ | Low | $$0.418607$$ / $$418$$ / $$+0.328$$ | Low |
| $$39$$ | $$0.0260$$ | $$0.074077$$ / $$74$$ / $$+2.526$$ | Low（末步跨度 $$\Delta\sigma = 0.074$$） | $$0.117651$$ / $$117$$ / $$+2.015$$ | Low（末步跨度 $$\Delta\sigma = 0.118$$） |
| $$40$$（终端） | — | $$0.000000$$ | 结束进入 VAE | $$0.000000$$ | 结束进入 VAE |

以 40 步计，`flow_shift = 3.0` 分配 **13 步高噪 + 27 步低噪**（高噪占比 $$32.5\%$$），`flow_shift = 5.0` 分配 **17 步高噪 + 23 步低噪**（高噪占比 $$42.5\%$$）。提高 `flow_shift` 会把更多迭代预算倾斜给高噪声专家，在高分辨率（720P）下给予全局结构与运动规划更充裕的步数。

### 3. 显式双路 CFG 与二阶 UniPC（`bh2`）预测-校正闭环

Wan2.2-T2V-A14B 保留**显式双路 CFG**，未将引导强度蒸馏入模型权重。每个采样步 $$k$$ 中，当前激活的专家网络 $$f_\theta^{(e_k)}$$ 先后以正向文本嵌入 $$c_{\mathrm{pos}}$$ 与负向文本嵌入 $$c_{\mathrm{neg}}$$ 各执行一次完整前向，随后按当前阶段引导强度 $$w_k \in \{4.0, 3.0\}$$ 线性外推合成速度：

$$
v_{\mathrm{cfg},k} = f_\theta^{(e_k)}(z_k, t_k, c_{\mathrm{neg}}) + w_k \Bigl(f_\theta^{(e_k)}(z_k, t_k, c_{\mathrm{pos}}) - f_\theta^{(e_k)}(z_k, t_k, c_{\mathrm{neg}})\Bigr).
$$

整个 40 步去噪过程共触发 **$$80$$ 次 14.29B DiT 前向**（`s=3.0` 下为 26 次高噪 + 54 次低噪；`s=5.0` 下为 34 次高噪 + 46 次低噪）。高噪阶段使用更高的 $$w_1 = 4.0$$ 以强化文本语义对齐与主体构图，低噪阶段降至 $$w_2 = 3.0$$ 以避免细节过饱和与高频伪影。

随后，合成速度 $$v_{\mathrm{cfg},k}$$ 送入 `UniPCMultistepScheduler.step`。与一阶 Euler 仅用当前步单点斜率前进不同，仓库默认配置启用二阶预测-校正器（`solver_order = 2`、`solver_type = "bh2"`、`predict_x0 = True`、`lower_order_final = True`），在对数信噪比坐标系 $$\lambda_k = \ln((1 - \sigma_k)/\sigma_k)$$ 上求解流匹配 ODE，步长记为 $$h_k = \lambda_{k+1} - \lambda_k > 0$$，衰减因子 $$B(h) = e^{-h} - 1$$。调度器内部维护长度 $$2$$ 的环形缓冲区存储最近干净数据估计 $$m_k = \hat z_{\mathrm{clean},k} = z_k - \sigma_k\, v_{\mathrm{cfg},k}$$ 以及上一步输入潜变量 `last_sample`：

1. **首步（$$k = 0$$，一阶启动）**：历史缓冲区尚空，跳过校正器，直接以一阶 UniP 预测推进：

$$
z_1 = \frac{\sigma_1}{\sigma_0}\, z_0 - \alpha_1 B(h_0)\, m_0 = \frac{\sigma_1}{\sigma_0}\, z_0 + \alpha_1(1 - e^{-h_0})\, m_0.
$$

2. **中段步（$$1 \le k \le N - 2$$，先 UniC 校正，后 UniP 二阶预测）**：
   - **校正阶段（UniC）**：拿到新一步的模型估计 $$m_k$$ 后，利用上一步的潜变量 $$z_{k-1}$$、上一步步长 $$h_{k-1}$$ 与差分 $$D_1 = m_k - m_{k-1}$$，先对当前位置 $$z_k$$ 做二阶回溯校正（`bh2` 权重 $$B(h_{k-1})$$），修正前一步预测的截断误差，得到更精确的 $$\tilde z_k$$。
   - **预测阶段（UniP）**：基于校正后的 $$\tilde z_k$$，结合当前估计 $$m_k$$ 与历史斜率 $$D_1 / r_1$$（其中 $$r_1 = (\lambda_{k-1} - \lambda_k)/h_k$$），以二阶多步外推计算下一步潜变量 $$z_{k+1}$$。
3. **末步（$$k = N - 1$$，降阶归零）**：由于 $$\sigma_N = 0$$、$$\alpha_N = 1$$，`lower_order_final = True` 将最终步自动降为一阶更新，消除末步高阶外推的数值过冲，直接稳定收敛至最终干净潜变量 $$z_N$$。

### 4. 不同推理生态的调度器口径对照

由于 `Wan2.2-T2V-A14B` 同时在 Hugging Face Diffusers、`vllm-omni` 与官方原生仓库 `Wan-Video/Wan2.2` 中维护，三者在默认 `flow_shift` 与可选求解器上存在细微差异，整理如下便于跨框架复现对照：

| 实现生态 | 默认求解器 | 默认 `flow_shift` | 专家切换与 CFG 默认配置 | 差异要点 |
| --- | --- | --- | --- | --- |
| **HF Diffusers 权重包（本文主口径）** | `UniPCMultistepScheduler`（`bh2`, order=2） | `scheduler_config.json` 为 `3.0`；`WanPipeline` docstring 建议 720P 改设 `5.0`、480P 用 `3.0` | `boundary_ratio=0.875`；`guidance_scale=4.0`（High）、`guidance_scale_2=3.0`（Low） | 直接加载 `from_pretrained` 默认使用 `flow_shift=3.0`，需手动替换 scheduler 才会切到 `5.0` |
| **`vllm-omni` 适配实现** | 默认 `FlowUniPCMultistepScheduler`；支持切换 `WanEulerScheduler` | 引擎默认 `5.0`（可按请求覆盖） | `boundary_ratio=0.875`；同 Diffusers，高噪用 `guidance_scale`、低噪用 `guidance_scale_2` | 提供一阶 Euler 选项（$$z_{k+1} = z_k + (\sigma_{k+1} - \sigma_k)v_k$$），便于低步数蒸馏变体或对比评测 |
| **官方原生 `Wan-Video/Wan2.2`** | `unipc`（同二阶 `bh2`）或 `dpm++` | 随任务配置切换（如 40 步 720P/480P 脚本常用较高偏移值如 `12.0` 或 `5.0`） | `boundary = 0.875`；高低专家分别配置独立 `sample_guide_scale` | 额外内置可选的前置 Prompt Extension（Dashscope `qwen-plus` 或本地 `Qwen2.5-Instruct` 扩写） |

无论选用哪套调度参数，送入单步 14.29B 专家网络 `WanTransformer3DModel` 的接口契约完全一致：输入带噪潜张量 $$z_k \in \mathbb{R}^{16 \times T_l \times H_l \times W_l}$$、离散标量时间步 $$t_k$$、以及定长文本嵌入 $$c \in \mathbb{R}^{512 \times 4096}$$，输出同形状的速度预测 $$v \in \mathbb{R}^{16 \times T_l \times H_l \times W_l}$$。

## 四、`WanTransformer3DModel`：单步 14.29B 专家网络

高噪声专家 `transformer` 与低噪声专家 `transformer_2` 共享完全相同的 `WanTransformer3DModel` 结构配置，仅各自持有独立训练的权重文件。本章剖析单个 14.288B 专家网络的完整前向路径、核心算子设计及逐模块精确参数量。

### 1. 网络拓扑与单步前向总览

单步专家网络由三大区段组成：**输入嵌入与条件投影区**（三维 patchify、文本 MLP、全局共享时间调制、3D 因子化 RoPE 表）、**40 层解耦交叉注意力 DiT 主干**（`WanTransformerBlock`），以及**末层调制与反 patchify 输出头**。

```mermaid
flowchart TB
    Z["带噪潜变量 z_k<br/>(16, T_l, H_l, W_l)"] --> PE["patch_embedding<br/>Conv3d(16→5120, k=s=(1,2,2))<br/>展平为 (N_v, 5120)"]
    T["离散时间步 t_k (标量)"] --> TE["Timesteps(256) → time_embedder (FP32)<br/>256 → 5120 → 5120, 输出 temb"]
    TE --> TP["SiLU → time_proj (5120 → 30720)<br/>全局共享 6 组调制 (6, 5120)"]
    C["UMT5 文本嵌入 c<br/>(512, 4096)"] --> TXE["text_embedder<br/>4096 → GELU-tanh → 5120<br/>输出 enc_h: (512, 5120)"]
    ROPE["WanRotaryPosEmbed (FP64)<br/>3D 因子化 RoPE: (44, 42, 42)<br/>θ = 10000, max_seq = 1024"]

    PE --> B0["40 × WanTransformerBlock<br/>隐藏维 d=5120, 40 头 × 128 维<br/>Self-Attn → Cross-Attn → FFN"]
    TP -->|"全部 40 层共享基础调制"| B0
    TXE -->|"全部 40 层共享文本 K/V"| B0
    ROPE -->|"仅注入 attn1 的 Q/K"| B0

    B0 --> HEAD["输出头 (FP32 调制)<br/>scale_shift_table(2,5120) + temb<br/>Non-affine LayerNorm → proj_out(5120→64)"]
    TE -->|"temb (5120)"| HEAD
    HEAD --> UNPATCH["unpatchify<br/>(N_v, 64) → (16, T_l, H_l, W_l)"]
    UNPATCH --> OUT["速度预测 v_k<br/>(16, T_l, H_l, W_l)"]
```

输入区段的四项关键设计如下：

1. **三维 Patchify（`patch_embedding`）**：采用无重叠三维卷积 `Conv3d(16 → 5120, kernel_size=(1, 2, 2), stride=(1, 2, 2), bias=True)`。时间维核宽为 $$1$$（不合并潜帧），空间高宽各按 $$2\times 2$$ 打包，将每个 $$(1, 2, 2)$$ 潜空间单元（共 $$16 \times 1 \times 2 \times 2 = 64$$ 标量）映射为 $$5120$$ 维视觉 token，展平转置后得到形状 $$(N_v, 5120)$$（81 帧 720P 样例中 $$N_v = 21 \times 45 \times 80 = 75{,}600$$）。
2. **文本投影（`text_embedder`）**：两层含偏置线性层 `Linear(4096 → 5120) → GELU(tanh 近似) → Linear(5120 → 5120)`，将定长 $$(512, 4096)$$ 语义特征对齐到主干宽度 $$(512, 5120)$$。
3. **全局共享时间调制（`time_embedder` + `time_proj`）**：离散时间步 $$t_k$$ 先通过 256 维正余弦编码（`flip_sin_to_cos=True`、`downscale_freq_shift=0`），再在 **FP32 精度** 下经 `time_embedder`（`256 → 5120 → SiLU → 5120`）得到全局时间向量 `temb (5120)`；随后经 `SiLU` 与单个大线性层 `time_proj (5120 → 30720)` 一次性生成 **6 组共享调制基向量 `(6, 5120)`**。与为每层分配独立 AdaLN 线性投影的常规 DiT（如 MiniMax-H3 的 50 层独立 AdaLN 合计耗费 13.01B 参数）截然不同，Wan2.2 只在网络入口做一次 `5120 → 30720` 投影（仅 157.3M 参数），所有 40 层仅靠各自的轻量级可学习偏置表 `scale_shift_table (1, 6, 5120)` 区分逐层调制行为，使时间条件参数总量压缩了近两个数量级。
4. **3D 因子化旋转位置编码（`WanRotaryPosEmbed`）**：单头维度 $$d_{\mathrm{head}} = 128$$ 拆分为时间、高度、宽度三段独立频率子空间：

$$
d_h = d_w = 2 \times \lfloor 128 / 6 \rfloor = 42, \qquad d_t = 128 - d_h - d_w = 44.
$$

三轴均使用基频 $$\theta = 10{,}000$$、最大坐标长度 $$1024$$，在 FP64 下预计算复指数频率表；运行期按每个视觉 token 的三维网格坐标 $$(t, h, w)$$ 查表拼接为完整的 $$128$$ 维旋转因子，以相邻偶数/奇数通道对 $$(2j, 2j+1)$$ 形式执行复数旋转。该 3D RoPE **仅作用于自注意力 `attn1` 的 `Q` 与 `K`**，不施加于交叉注意力 `attn2` 与文本序列。

### 2. 单层 `WanTransformerBlock` 内部算子链

40 层主干全部由结构一致的 **`WanTransformerBlock`** 堆叠而成，采用**解耦交叉注意力（Decoupled Cross-Attention）**范式：视觉 token 单独在主干流中传播，文本 token 通过独立的交叉注意力子层注入，且**只有自注意力与 FFN 受时间步 AdaLN 门控调制，交叉注意力保持无时间调制的纯仿射归一化与标准残差**。

```mermaid
flowchart TB
    IN["层输入 x: (N_v, 5120)"] --> SPLIT1["残差分支保存 x"]
    TP["共享 timestep_proj (6, 5120)"] --> ADD["FP32 逐元素相加<br/>+ 本层 scale_shift_table (1, 6, 5120)"]
    ADD --> S1["shift_msa, scale_msa, gate_msa"]
    ADD --> S2["c_shift_msa, c_scale_msa, c_gate_msa"]

    IN --> LN1["norm1: Non-affine FP32LayerNorm(5120)<br/>AdaLN: x_norm · (1 + scale_msa) + shift_msa"]
    S1 --> LN1
    LN1 --> QKV1["attn1: to_q / to_k / to_v (5120→5120, bias)"]
    QKV1 --> QKN1["全维 QK-Norm: RMSNorm(5120)<br/>rms_norm_across_heads（拆头之前）"]
    QKN1 --> R1["拆头 (40, 128) → Q, K 施加 3D RoPE"]
    R1 --> SDPA1["全 3D 双向 SDPA (N_v × N_v)<br/>→ to_out (5120→5120, bias)"]
    SDPA1 --> GATE1["FP32 门控残差<br/>x ← x + gate_msa · attn1_out"]
    SPLIT1 --> GATE1
    S1 --> GATE1

    GATE1 --> LN2["norm2: Affine FP32LayerNorm(5120)<br/>无 AdaLN 调制"]
    ENC["文本 enc_h (512, 5120)"] --> KV2["attn2: to_k / to_v (5120→5120, bias)"]
    LN2 --> Q2["attn2: to_q (5120→5120, bias)"]
    Q2 --> QKN2["全维 QK-Norm: RMSNorm(5120)<br/>拆头 (40, 128), 无 RoPE"]
    KV2 --> QKN2
    QKN2 --> SDPA2["无掩码 Cross-SDPA (N_v × 512)<br/>→ to_out (5120→5120, bias)"]
    SDPA2 --> RES2["直接残差（无门控）<br/>x ← x + attn2_out"]
    GATE1 --> RES2

    RES2 --> LN3["norm3: Non-affine FP32LayerNorm(5120)<br/>AdaLN: x_norm · (1 + c_scale_msa) + c_shift_msa"]
    S2 --> LN3
    LN3 --> FFN["2 层 MLP: 5120 → 13824 (GELU-tanh) → 5120<br/>含偏置，非 SwiGLU"]
    FFN --> GATE3["FP32 门控残差<br/>x ← x + c_gate_msa · ff_out"]
    RES2 --> GATE3
    S2 --> GATE3
    GATE3 --> OUT["层输出 x: (N_v, 5120)"]
```

对照源码 `WanTransformerBlock.forward`，有四项架构细节值得重点记录：

- **全维 QK-Norm（`rms_norm_across_heads`）**：`attn1` 与 `attn2` 均开启 `qk_norm="rms_norm_across_heads"`。与常规按单头 $$128$$ 维独立计算的 Per-Head RMSNorm 不同，Wan2.2 在线性投影之后、**拆分 40 个注意力头之前**，直接对整个 $$5120$$ 维向量执行单次 `RMSNorm(5120)`（可学习缩放权重维度为 $$5120$$），再 `unflatten` 为 `(40, 128)`。这种跨头归一化在保持注意力 logit 数值稳定的同时，保留了不同注意力头之间的相对能量比例。
- **FP32 归一化与残差累加护栏**：层内三个 LayerNorm（`norm1`、`norm2`、`norm3`）与输出头 `norm_out` 均为 `FP32LayerNorm`，调制加减与门控残差乘加全部先转 FP32 计算再转回 BF16，防止 40 层深度叠加下的 BF16 舍入漂移。
- **无调制的交叉注意力子层**：`norm2` 是层内唯一带有可学习仿射参数（`weight, bias`）的归一化层；`attn2` 既不接收时间步 `shift/scale`，也不在残差支路乘以时间步 `gate`。这意味着文本语义在任意噪声水平下以恒定的残差增益注入视觉特征，而时间步对“多强地混合全局上下文、多强地激活非线性变换”的调度权集中落在 `attn1` 与 `ffn` 上。
- **两层 GELU-tanh MLP**：`ffn` 采用标准两层全连接 `5120 → 13824 → 5120`（扩张比 $$13824 / 5120 = 2.7$$，含偏置，激活函数 `gelu-approximate`），包含两个权重矩阵而非 SwiGLU 的三矩阵门控结构。在 81 帧 720P 样例中，单步 `attn1` 的全三维自注意力矩阵边长达到 $$N_v = 75{,}600$$，是整个 14.29B 前向中二次复杂度的核心热点。

经过 40 层主干后，输出头以 `scale_shift_table (1, 2, 5120)` 加上全局 `temb` 生成末层 `(shift, scale)`，对 `FP32LayerNorm(5120)` 调制后经 `proj_out (5120 → 64, bias=True)` 映射回每个 patch 的 64 个潜标量，再按 `(T_p, H_p, W_p, 1, 2, 2, 16) → (16, T_l, H_l, W_l)` 执行逆排列（unpatchify），输出最终速度场预测 $$v_k$$。

### 3. 单专家与整机精确参数量构成

逐模块核对 `Wan2.2-T2V-A14B-Diffusers` 中 `transformer/diffusion_pytorch_model.safetensors.index.json`（FP32 载荷总计 `57,153,966,336` 字节，对应 `14,288,491,584` 参数）及 `transformer_2` 的同构配置，单专家与全系统精确参数分布如下：

| 层级 / 模块 | 计算表达式 | 精确参数量 | 占单专家比例 |
| --- | --- | --- | --- |
| `patch_embedding` | $$16 \times 5120 \times 1 \times 2 \times 2 + 5120$$ | $$332{,}800$$ | $$0.00\%$$ |
| `condition_embedder.text_embedder` | $$(4096 \times 5120 + 5120) + (5120^2 + 5120)$$ | $$47{,}196{,}160$$ | $$0.33\%$$ |
| `condition_embedder.time_embedder` + `time_proj` | $$(256 \times 5120 + 5120) + (5120^2 + 5120) + (5120 \times 30720 + 30720)$$ | $$184{,}852{,}480$$ | $$1.29\%$$ |
| $$40 \times$$ `attn1`（自注意力 QKV/Out + 全维 QK-Norm） | $$40 \times \bigl(4(5120^2 + 5120) + 2 \times 5120\bigr)$$ | $$4{,}195{,}532{,}800$$ | $$29.36\%$$ |
| $$40 \times$$ (`attn2` + `norm2`)（交叉注意力 + 仿射 LN） | $$40 \times \bigl(4(5120^2 + 5120) + 4 \times 5120\bigr)$$ | $$4{,}195{,}942{,}400$$ | $$29.37\%$$ |
| $$40 \times$$ `ffn`（2 层 GELU-tanh MLP） | $$40 \times \bigl(2 \times 5120 \times 13824 + 13824 + 5120\bigr)$$ | $$5{,}663{,}068{,}160$$ | $$39.63\%$$ |
| $$40 \times$$ 层内 `scale_shift_table` | $$40 \times (6 \times 5120)$$ | $$1{,}228{,}800$$ | $$0.01\%$$ |
| 输出头（`scale_shift_table` + `proj_out`） | $$(2 \times 5120) + (5120 \times 64 + 64)$$ | $$337{,}984$$ | $$0.00\%$$ |
| **单专家 `WanTransformer3DModel` 合计** | — | **$$14{,}288{,}491{,}584$$（14.288B）** | **$$100.00\%$$** |
| **双专家合计（`transformer` + `transformer_2`）** | $$2 \times 14{,}288{,}491{,}584$$ | **$$28{,}576{,}983{,}168$$（28.577B）** | 单步激活 14.288B |
| **全系统合计（双专家 + UMT5 + VAE）** | $$28.577\mathrm{B} + 5.681\mathrm{B} + 0.127\mathrm{B}$$ | **$$34{,}384{,}786{,}035$$（34.385B）** | 含推理休眠的 VAE Encoder 53.60M |

参数分布清晰反映出 Wan2.2-T2V-A14B 的容量分配取向：
1. **主干极度集中于注意力与 FFN**：`attn1`（29.36%）、`attn2`（29.37%）与 `ffn`（39.63%）三者合计占据单专家 **98.36%** 的参数；因共享全局 `time_proj`，全部时间调制与条件映射权重加总仅占 **1.63%**。
2. **关于官方“27B”口径的说明**：官方 README 中将双专家合计参数口语化表述为“每专家约 14B，总计 27B”；按权重文件精确统计，单专家为 `14.288B`，双专家实际为 `28.577B`，连同 UMT5 与 VAE 的完整发布包总计 `34.385B`。

## 五、全链路张量形状速查、请求级可配边界与架构对照

### 1. 全链路张量形状速查（抽象公式与 81 帧 720P 样例）

下表按单请求前向时间线串联全部关键张量节点（均省略 batch 维 $$B=1$$，标注精度以官方 Diffusers 标准推理为准）：

| 阶段 | 计算节点 | 抽象张量形状 | 81 帧 720P 样例形状 | 精度 / 频次 |
| --- | --- | --- | --- | --- |
| 一、条件编码 | 原始正/负向 Prompt 分词 | `(L_txt,)`，$$L_{\mathrm{txt}}=512$$ | `(512,)` | int64，1 次 |
| 一、条件编码 | UMT5 输出并右侧零填充 `c_pos, c_neg` | `(512, 4096)` | `(512, 4096)` | BF16，1 次 |
| 二、去噪入口 | 初始高斯噪声潜变量 $$z_0$$ | `(16, T_l, H_l, W_l)` | `(16, 21, 90, 160)` | FP32 采样 → BF16 |
| 二、单步 DiT | `patch_embedding` 视觉 token | `(N_v, 5120)`，$$N_v = T_l \cdot \frac{H_l}{2} \cdot \frac{W_l}{2}$$ | `(75600, 5120)` | BF16，80 次前向 |
| 二、单步 DiT | `text_embedder` 文本上下文 | `(512, 5120)` | `(512, 5120)` | BF16，80 次前向 |
| 二、单步 DiT | `time_embedder` / `time_proj` 调制基 | `temb: (5120,)` / `proj: (6, 5120)` | `(5120,)` / `(6, 5120)` | FP32，80 次前向 |
| 二、单步 DiT | 3D 因子化 RoPE 频率表 | `(N_v, 128)`（轴拆分 $$44+42+42$$） | `(75600, 128)` | FP64 预计算 |
| 二、单步 DiT | `attn1` 多头 Q / K / V（拆头后） | `(40, N_v, 128)` | `(40, 75600, 128)` | BF16，每步 40 层 |
| 二、单步 DiT | `attn2` 多头 Q 与文本 K / V | Q: `(40, N_v, 128)`；K, V: `(40, 512, 128)` | Q: `(40, 75600, 128)`；K, V: `(40, 512, 128)` | BF16，每步 40 层 |
| 二、单步 DiT | `ffn` 隐藏层激活 | `(N_v, 13824)` | `(75600, 13824)` | BF16，每步 40 层 |
| 二、单步 DiT | `proj_out` + unpatchify 速度输出 $$v_k$$ | `(N_v, 64) → (16, T_l, H_l, W_l)` | `(75600, 64) → (16, 21, 90, 160)` | BF16，80 次前向 |
| 二、调度更新 | 显式双路 CFG 合成 + UniPC-2 更新 | `(16, T_l, H_l, W_l)` | `(16, 21, 90, 160)` | FP32，40 步 |
| 三、VAE 解码 | 反标准化 + `post_quant_conv` | `(16, T_l, H_l, W_l)` | `(16, 21, 90, 160)` | FP32，1 次 |
| 三、VAE 解码 | 首潜帧 $$i=0$$ 因果解码输出 | `(3, 1, H, W)` | `(3, 1, 720, 1280)` | FP32，1 次 |
| 三、VAE 解码 | 后续潜帧 $$i=1 \dots T_l-1$$ 逐块解码输出 | `(3, 4, H, W)` / 块 | `(3, 4, 720, 1280)` $$\times 20$$ 块 | FP32，20 次循环 |
| 三、最终输出 | 拼接并截断至 $$[-1, 1]$$ 的 RGB 视频 | `(3, F, H, W)` | `(3, 81, 720, 1280)`（16 FPS） | FP32，1 次 |

### 2. 请求级可配参数与边界：去噪步数与视频时长

上文贯穿样例采用的 `40` 步与 `81` 帧均为默认推荐值，在 Diffusers `WanPipeline` 与 `vllm-omni`（`OmniDiffusionSamplingParams`）中均支持按请求动态配置，但各自受到明确的算法与硬件边界约束：

- **去噪步数（`num_inference_steps`）**：
  - **可配性与默认口径**：外循环迭代步数 $$N$$ 直接对应 `num_inference_steps`，常规 Wan2.2-T2V-A14B 在 Diffusers 示例与 `vllm-omni`（`pipeline_wan2_2.py`）中默认均为 `40`，调用方可在每次请求时覆盖为任意正整数；调度器随即按 `set_timesteps(N)` 重算噪声表 $$\sigma_k$$ 与时间步 $$t_k$$。
  - **联动缩放规律**：开启显式双路 CFG 时，DiT 前向总次数线性缩放为 $$2N$$；因专家切换锚定在噪声/SNR 阈值 `boundary_ratio = 0.875`（$$t_k \ge 875$$ vs $$t_k < 875$$）而非固定步号，高低噪声专家的步数按比例自动重分（例如 `flow_shift = 5.0` 下高噪专家始终约占 $$42.5\%$$，$$N=20 / 40 / 50$$ 分别对应 $$9+11$$、$$17+23$$、$$21+29$$ 步）。未蒸馏权重配合二阶 UniPC 建议保持在 30～50 步区间。
  - **蒸馏变体例外**：在 `vllm-omni` 中，若加载 FastWan DMD 蒸馏权重（`is_dmd=True`），流水线会忽略请求级 `num_inference_steps`，锁定为蒸馏固定的少数离散跳步（`FASTWAN_DMD_TIMESTEPS`）。
- **视频时长与帧数（`num_frames`）**：
  - **离散步进约束**：受 `AutoencoderKLWan` 首帧独立 + 后续每 4 帧成组的因果压缩约束，合法帧数必须满足 $$F = 4k + 1$$（如 `1` 帧退化为单帧生图、`33` 帧 $$\approx 2\ \mathrm{s}$$、`49` 帧 $$\approx 3\ \mathrm{s}$$、`81` 帧 $$\approx 5\ \mathrm{s}$$）。在 `vllm-omni`（`conditioning.py`）与 Diffusers 中默认 `81` 帧，传入非 $$4k+1$$ 数值时自动向下对齐为 `frames // 4 * 4 + 1`。
  - **三层上限对比**：

| 限制层级 | 帧数 / 时长上限（@ 16 FPS） | 触发机制与工程表现 |
| --- | --- | --- |
| **最佳画质窗口（训练分布）** | **$$\le 81$$ 帧（约 5 秒）** | 官方原生支持的稳定高质量长度；小幅外推至 $$97\text{–}121$$ 帧（$$6\text{–}7.5\ \mathrm{s}$$）仍可生成，更长单次前向易出现动作循环、场景漂移或主体退化 |
| **算力与显存瓶颈（$$O(N_v^2)$$）** | 随分辨率与并行度受限 | 视觉 token $$N_v = T_l \cdot \frac{H}{16} \cdot \frac{W}{16}$$ 随帧数线性增长，40 层全 3D 自注意力算力呈平方增长：720P 下 81 帧为 $$75{,}600$$ token，161 帧（10s）飙升至 $$147{,}600$$ token（注意力算力近 $$4\times$$）；480P 下同帧数分别仅 $$32{,}760$$ 与 $$63{,}960$$ token |
| **架构硬上限（RoPE 索引表）** | **$$4093$$ 帧（约 255.8 秒）** | `WanRotaryPosEmbed` 预计算表上限 `rope_max_seq_len = 1024`，强制 $$T_l = (F-1)/4 + 1 \le 1024$$，超限直接越界报错（因果 VAE 流式解码本身无硬帧数上限） |

工程上若需生成超过 10 秒的长视频，常规做法以 T2V-A14B 生成首段 5 秒片段，再取末帧交由 `Wan2.2-I2V-A14B` 分段续写拼接，而非单次大幅调高 `num_frames`。

### 3. Wan2.2-T2V-A14B 与 MiniMax-H3 架构对照

将 Wan2.2-T2V-A14B 与同样已完成全链路源码剖析的 **MiniMax-H3 Base** 并置对比，可以清晰看到两条截然不同的大型视频扩散架构路线——前者以**解耦交叉注意力 + 时间步级 MoE 双专家 + 高阶多步求解器**追求纯视觉生成质量与容量性价比，后者以**单流多模态联合打包 + 全层独立 AdaLN + 音画双时间表 + CFG 蒸馏**实现原生音视频联合生成：

| 对比维度 | Wan2.2-T2V-A14B（本文） | MiniMax-H3 Base |
| --- | --- | --- |
| **生成模态与任务** | 纯视频生成（T2V，480P/720P @ 16 FPS） | 原生音视频联合生成（24 FPS 视频 + 32 kHz 立体声，支持 T2VA / FL2VA / Ref2VA） |
| **条件编码器** | `UMT5EncoderModel`（5.681B，24 层，固定 512 右侧零填充） | `H3-Encoder`（Qwen3-VL-32B 第 50 层语义前缀，多模态变长） |
| **视频 VAE 拓扑** | `AutoencoderKLWan`（0.127B，全因果 3D CNN，$$4\times 8\times 8$$，16 通道，逐潜帧 `CACHE_T=2`） | `H3-VisualVAE`（因果 3D CNN 编码 + 36 层 ViT3D 解码，$$4\times 16\times 16$$ 级别潜空间） |
| **DiT 架构范式** | **解耦交叉注意力 DiT**（视觉主干 + 独立无调制文本 Cross-Attn） | **单流全注意力 DiT**（文本、视觉、音频 token 拼接为统一序列） |
| **专家路由与参数量** | **时间步级 2 专家 MoE**：总 DiT 28.577B，单步激活 14.288B（40 层，$$d=5120$$） | 稠密单主干 33.12B（50 层，单步全量激活） |
| **时间调制开销** | 全局共享 `time_proj`（184.9M）+ 每层微表（合计 1.23M），**仅占单专家 1.30%** | 每层独立 AdaLN 投影，**AdaLN 合计 13.01B（占主干约 39%）** |
| **位置编码与 QK-Norm** | 3D 因子化 RoPE（`44/42/42`，仅视觉自注意）；全维 `rms_norm_across_heads`（5120 维） | 三维多模态 MM-RoPE（统一对齐文本/视频/音频）；Per-Head QK-Norm |
| **FFN 结构** | 2 层 `GELU-tanh` MLP（$$5120 \to 13824 \to 5120$$） | 门控 SwiGLU FFN |
| **流匹配极性与速度** | 反向流 $$z(\sigma)=(1-\sigma)z_{\mathrm{clean}}+\sigma\varepsilon$$，$$t \in [999 \to 0]$$，$$v = \varepsilon - z_{\mathrm{clean}}$$ | 正向流 $$t = 1-\sigma \in [0 \to 1]$$，$$v = z_{\mathrm{clean}} - \varepsilon$$ |
| **采样求解器与步数** | 2 阶预测-校正 `UniPCMultistepScheduler`（`bh2`），40 步，单路时间偏移（`s=3.0/5.0`） | 1 阶确定性 Euler，50 步，音画双时间偏移（$$s_v=12$$、$$s_a=3$$） |
| **CFG 机制与前向次数** | **显式双路 CFG**（高噪 $$w=4.0$$ / 低噪 $$w=3.0$$），40 步 = **80 次** 14.29B 前向 | **CFG 蒸馏入权重**，单路前向，50 步 = **50 次** 33.12B 前向 |

从单请求总计算量来看，Wan2.2-T2V-A14B 以 80 次 14.29B 前向（等效约 $$1.14 \times 10^{12}$$ 参数-步乘积）对标 MiniMax-H3 的 50 次 33.12B 前向（等效约 $$1.66 \times 10^{12}$$ 参数-步乘积），但前者因为视觉 VAE 空间压缩为 $$8\times 8$$（720P 81 帧产生 $$75{,}600$$ 视觉 token），长序列自注意力的二次项计算比重更为突出；这也直接解释了为何 Wan2.2 家族在同一代发布中同步推出了搭载 $$4\times 16\times 16$$ 高压缩 VAE 的 TI2V-5B 分支。

### 4. Wan2.2 产品家族与系统边界

梳理开源仓库与官方 README，Wan2.2 系列的核心架构边界与未披露项如下：

1. **三大开源模型分支的分工**：
   - **`Wan2.2-T2V-A14B`**（本文对象）：480P / 720P @ 16 FPS 纯文生视频；28.58B 双专家 MoE（单步激活 14.29B）+ `Wan2.1-VAE`（$$4\times 8\times 8$$，16 通道）。
   - **`Wan2.2-I2V-A14B`**：480P / 720P @ 16 FPS 图生视频；同样采用双专家 A14B MoE 与 $$4\times 8\times 8$$ VAE，通过将首帧条件潜变量与掩码在通道维拼接或逐 patch 时间步展开（`expand_timesteps`）注入 DiT，与 T2V 共用主干拓扑但输入通道与条件组装路径不同。
   - **`Wan2.2-TI2V-5B`**：720P @ **24 FPS** 文/图生视频统一模型；改为 **5B 稠密单主干**（无 MoE 双专家），配套全新高压缩 **`Wan2.2-VAE`**（压缩率 **$$4 \times 16 \times 16$$**，通道数更高，叠加 $$1\times 2\times 2$$ patchify 后整体达到 **$$4 \times 32 \times 32$$** 压缩比），使单张消费级 GPU（如 RTX 4090）可在无特殊加速下直接生成 5 秒 720P@24fps 视频。
2. **前置 Prompt Extension 属于外围可选流程**：官方 `Wan-Video/Wan2.2` 推理脚本推荐借助云端 `qwen-plus` 或本地 `Qwen2.5-3B/7B/14B-Instruct` 对简短提示词做镜头、光影与动作细节扩写后再送入 UMT5；在 `WanPipeline`（Diffusers）中该步骤不包含于流水线内部，需由调用方按需外挂。
3. **训练配方与评估细节的公开边界**：官方公开了 MoE 双专家相比 Wan2.1 单主干的验证集损失对比结论，以及相对 Wan2.1 训练集扩充 $$+65.6\%$$ 图像与 $$+83.2\%$$ 视频的数据规模增幅；但具体的分阶段训练课程、高/低噪声专家的损失采样区间重叠策略、电影级美学标签的自动标注模型与过滤阈值未在开源代码与权重配置中披露。

## 参考来源与核对版本

- **权重与配置文件（精确核对参数量与超参）**：本地克隆 `Wan-AI/Wan2.2-T2V-A14B-Diffusers`（Git commit `5be7df9619b54f4e2667b2755bc6a756675b5cd7`），含 `model_index.json`、`README.md`、`text_encoder/config.json`、`transformer/config.json`、`transformer_2/config.json`、`vae/config.json`、`scheduler/scheduler_config.json` 及各子模块 `*.safetensors.index.json`。
- **上游参考源码（核对前向算子与调度公式）**：Hugging Face `diffusers` 主分支源码（`pipeline_wan.py`、`transformer_wan.py`、`autoencoder_kl_wan.py`、`scheduling_unipc_multistep.py`）。
- **推理生态差异核对**：本地克隆 `vllm-omni`（Git commit `6acff2a58062349cf8349dd39f0bd4b1fd903fe5`，`vllm_omni/diffusion/models/wan2_2/pipeline_wan2_2.py`）。
- **架构对照来源**：[MiniMax-H3 的模型架构与音视频联合生成]({% link _llm/minimax_h3.md %})（MiniMax-H3 Base 全链路架构拆解）。
