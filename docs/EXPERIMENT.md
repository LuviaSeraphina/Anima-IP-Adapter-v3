# 实验设计与结果解读

本文回答三个问题：**测了什么、测出什么、没测出什么**。

---

## 1. 研究问题

上游仓库 `Wenaka2004/comfyui-anima-ipadapter` 提供了一个 345 M 参数的
IP-Adapter v3 训练脚本（InstantCharacter 风格：SigLIP2 deep+shallow →
CrossLayerEncoder → TimeResampler → 28 层 IPCrossAttn）。三个问题：

- **Q1 可运行性**：这个脚本能否在作者机器之外跑通？
- **Q2 吞吐**：在两卡流水线设计下，如何提高吞吐？数据并行是否有效？
- **Q3 学习信号**：在只有公开数据（无配对、无 caption）的前提下，
  模型能学到什么、学不到什么？

---

## 2. 实验装置

**模型**：Anima-Base v1.0（2 B DiT，冻结）+ Qwen3-0.6B 文本编码器（冻结）
+ Qwen-Image VAE（冻结）+ SigLIP2-base-patch16-512（冻结）+ 可训练的 IP-Adapter（345.3 M，bf16）。

**损失**：flow matching，`MSE(pred, x0 - x1)`，sigma ~ U(0,1)；
图像 token 10% dropout，文本 10% dropout 到空 prompt。

**数据**：`Wenaka/anima-ip-adapter-dataset`，34.19 GB，14 个分片 ≈ 140,000 张；
本次解压 7 个分片 = 70,000 张。**无配对、无 caption**（见 `DATA.md`）。

**构造**：self-pair（ref = tgt），prompt 由两部分实验提供：
- 前段：Qwen3-VL-2B 生成的英文散文
- 后段：WD-EVA02/SwinV2 danbooru tagger 生成的 tag

**算力**：SAI `8A100M80`，1 节点 × 8×A100-SXM4-80GB，¥9.9/GPU·时。

---

## 3. 三次运行（变量对照）

| run | 卡数 | 并行方式 | 分辨率 | batch/步 | 有效 batch | prompt | 步数 | 目的 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `run1` | 2 | 流水线（cuda0=SigLIP+VAE，cuda1=DiT+TE+IPA） | 1024 | 4 | 4 | 散文 | 1,080 | 基线吞吐 |
| `dp1` | 5 | 数据并行（每进程 1 卡） | 1024 | 2 | 10 | 散文 | 2,000 | 并行扩展性 |
| `dp3` | 6 | 数据并行（每进程 1 卡） | 512 | 8 | 48 | tag | ~7,500 | 最终配置 |

三者都从**随机初始化**开始（`dp1`/`dp3` 分别从上一段的 checkpoint 续训，
但最初都是随机初始化——不是预训练权重）。

---

## 4. 测得的量

### 4.1 可运行性（Q1）

修复 3 个 bug 后才可运行（`ARCHITECTURE_FIXES.md`）。修复前：第一步前向即崩。
修复后：`encode_ref` / `forward_block` / backward / 保存 / 重新加载全部正常，
`load_state_dict(strict=False)` 结果 `missing=0, unexpected=0`。

**结论**：上游 v3 训练脚本在公开环境**不可直接运行**。这是本次最硬的结论。

### 4.2 吞吐（Q2）

| 配置 | 步/秒 | 图像/秒 | 相对基线 |
| --- | --- | --- | --- |
| 2 卡流水线 @1024, bs=4 | 0.47 | 1.9 | 1.0× |
| 5 卡 DP @1024, bs=2/rank | 0.92 | 9.2 | **4.8×** |
| 6 卡 DP @512, bs=8/rank | 见 RUN_LOG | ~40 | ~20× |

关键观察：
1. **数据并行近似线性**（2→5 卡，吞吐 4.8×），说明单卡不是通信瓶颈。
2. **分辨率是最强杠杆**：1024→512（token 数 1/4）配合 batch 8，吞吐提升约 4 倍，
   而作者文档里 Stage 2 本来就是 512px —— 用 1024 训 Stage 2 是纯粹的算力浪费。
3. 上游脚本的 2 卡流水线**无法扩展**：它把 SigLIP+VAE 绑在 cuda:0、DiT+TE+IPA 绑在 cuda:1，
   `torchrun --nproc_per_node=N` 会让 N 个进程抢占同一对卡。要并行必须改成
   "每进程独占一卡 + 手动 `all_reduce` 梯度"（本仓库的实现）。

### 4.3 学习信号（Q3）

- loss 从 ~0.49（step 1）降到 ~0.10（step 1,000），之后在 0.10–0.15 波动。
- 权重确实在更新：`[delta]` 日志显示四个参数组（intermediate_encoder / resampler /
  ip_cross_attns / ip_scales）都在变化，`[grad]` 非零。
- 定性采样见 `out/samples/`。

**定量评测结果（2026-12-08）**：IPA 开启 vs 关闭，SigLIP 全图余弦
0.5991 vs 0.6224，**delta = −0.023**。

诊断：`ip_scales` 均值训练 5,000 步后仍是 **0.0020**（初始 0.01），
注入分量只占注意力输出的 0.2% —— 模型学会了"忽略参考图"。

**结论**：loss 能降、梯度通畅、权重可加载，但**本次训练没有产生可测量的身份影响**。
原因已定位到注入门控，属可实现层面的问题（改初始 scale / lr 即可），
不是架构不可行。仍缺配对数据与身份级评测（见 §5）。

---

## 5. 这个实验没有证明什么（重要）

1. **没有配对数据**：所有训练都是 self-pair 自重建，Stage 2 的
   "同角色不同场景" 语义没有被训练到。任何"学会了角色迁移"的说法都缺乏依据。
2. **没有 caption 的 A/B**：散文 → tag 的切换基于"基座按 danbooru 词表训练"的
   先验判断，**没有**做同预算下的对照实验。tag 更好只是合理推断，不是实测结论。
3. **没有定量评测**：没有 FID / CLIP-I / 身份相似度 / 人工评分。
   只有 loss 曲线和少量定性采样。
4. **单一随机种子**，没有方差估计。
5. **步数远低于原配方**：约 12% 的步数（今晚）/ 3% 的图像量（对 10 万步而言）。
6. **没有 Stage 3**（1024px 精修）。

因此：**本次是一个"工程可行性 + 吞吐标定"实验，不是一次配方复现。**

---

## 6. 可复现性

- 代码：`scripts/`，补丁：`patches/`，环境：`requirements.txt` + `setup_env.sh`
- 数据构造：`scripts/prepare_data.sh`（下载→解压→打标→配对）
- 随机种子：`--seed`（默认 42），各 rank `seed+RANK`
- 所有作业参数：`configs/*.sbatch`，实跑记录：`RUN_LOG.md`
