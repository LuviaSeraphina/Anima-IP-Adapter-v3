# 下一轮该做什么（可执行）

前提：换一个有余量的账号（免费额度或预算 ≥ ¥3,000），目标是把本次的
"工程验证"升级成"配方复现"。

---

## 第 0 步：补数据（这是唯一真正卡住 v3 的地方）

> 如果你是接手执行的 agent，直接按 [`RUNBOOK.md`](RUNBOOK.md) 走，
> 里面有每一步的命令、期望输出和失败处理；本文是计划层说明。

### 0.1 全量图片

```bash
bash scripts/prepare_data.sh --shards 0-13 --dir data
# Home inode 不够时：tar 存 Home，作业启动时解压到节点本地 /tmp 再训练
```

### 0.2 全量 tag

```bash
python scripts/download_tagger.py --repo SmilingWolf/wd-eva02-large-tagger-v3 --dest tagger
python scripts/tag.py --dir data/images --out data/tags.jsonl --batch 32
```
WD-EVA02-large 比本次用的 SwinV2 更准（角色名召回更高），140k 约 15–25 分钟（1 卡）。

### 0.3 伪配对（把 self-pair 换成 role-aware pair）★ 最重要

现有数据没有配对信息，但可以用 SigLIP2 特征做近邻聚类：

```python
# 伪代码
emb = siglip_image_embeddings(140_000 张)          # 1024-d，L2 归一化，1 卡约 10 分钟
for i, e in enumerate(emb):
    nbrs = topk(e @ emb.T, k=20)
    cand = [j for j in nbrs if 0.75 <= cos(e, emb[j]) <= 0.95]   # 同角色、不同姿态
    pair(i, random.choice(cand))
```

- 相似度下界防"同一张图的变体"，上界防"不同角色但构图相似"
- 生成 `pairs.jsonl`：`{"ref_id": i, "tgt_id": j, "prompt": tags[j]}`
- 用 `scripts/build_pseudo_pairs.py` 生成，脚本会输出 `pair_stats.json`
- **自动质检**（`scripts/check_data.py`）：配对覆盖率 ≥ 50%、cos 中位数 0.86±0.07、
  p05 ≥ 0.72、哈希距离 ≥ 4、自配对 < 1%。不过门禁就不要开训
- 这一步的成败决定整个实验是不是 Stage 2

没有这一步，跑 10 万步也只是更强的自重建。

---

## 第 0.5 步：先把注入门控修好（2026-12-08 的负面结果）

本次 5,360 步训练后 `ip_scales` 均值只有 **0.0020**（初始化 0.01），
注入只占注意力输出的 0.2%，评测 delta = −0.023 —— **模型学会了忽略参考图**。

开跑前必须改：

```python
# scripts/train_ipa.py 里 IPAdapterSigLIP 的初始化
nn.Parameter(torch.full((1,), 0.01))     # → 改成 0.1 ~ 0.3
```

并把 `ip_scale_params` 的学习率从 `lr * 10` 改为 `lr * 50`（或单独设 1e-2）。
训练中**必须**盯日志里的 `[scales] min/max/mean`：**mean 不涨就立刻停**，
这说明注入没在学，继续烧步数没有意义。

## 第 1 步：Stage 2（512px，主力）

```bash
torchrun --standalone --nproc_per_node=8 scripts/train_ipa.py \
  --pairs-path data/pairs.jsonl --image-dir data/images \
  --output-dir out/stage2 --resolution 512 \
  --batch-size 8 --lr 2e-4 --num-steps 100000 --save-every 2000
```

| 项 | 值 |
| --- | --- |
| 卡数 | 8（整节点） |
| 有效 batch | 64 |
| 吞吐 | 实测 ~0.9 步/秒 → 40–60 图像/秒 |
| 墙钟 | **约 31 小时**（10 万步） |
| 费用 | 8 × 31 h × ¥9.9 ≈ **¥2,455**（免费额度则另计） |

**如果预算只有 ~¥800**：把 `--num-steps` 降到 30,000（约 9.3 小时），
足够看出趋势；但离作者配方仍远。

**中途检查点**（每 2,000 步存一次，可用于早停和 Stage 3 起点）：
- 5,000 步：采样必须能看出参考图的影响，否则先查数据/路径，别继续烧
- 20,000 步：身份应稳定，文本开始生效
- 50,000 步：loss 应进入平台

---

## 第 2 步：Stage 3（1024px 精修）

```bash
torchrun --standalone --nproc_per_node=8 scripts/train_ipa.py \
  --pairs-path data/pairs.jsonl --image-dir data/images \
  --output-dir out/stage3 --resolution 1024 --init-ipa out/stage2/ipa_step100000.safetensors \
  --batch-size 2 --lr 5e-5 --num-steps 20000 --save-every 2000
```

| 项 | 值 |
| --- | --- |
| 吞吐 | ~0.9 步/秒（bs=2/rank） |
| 墙钟 | 约 6.2 小时 |
| 费用 | 约 **¥490** |

---

## 第 3 步：评测（别再只看 loss）

1. **身份相似度**：对 200 张参考图，生成图与参考图的 SigLIP 余弦相似度，
   与「无 IPA 基线」对比，提升 ≥ 0.10 才算有效。
2. **文本遵循**：生成图与 prompt 的 CLIP 分数，对比 tag-only 与 prose-only 两种 caption。
3. **定性网格**：固定 seed、固定 prompt，不同参考图 × 不同场景，人眼看一致性。
4. **消融**：tag vs prose（同预算）、pairs vs self-pairs —— 这两组对照本次没做。

---

## 第 4 步：发布

- 权重上传 HuggingFace（不要放 GitHub，单个 690 MB）
- GitHub 放代码 + `manifest.json`（含 sha256）+ 采样网格
- README 里写明：数据来源、caption 来源、训练步数、GPU 型号、**未做的消融**

---

## 决策清单（开跑前逐条打勾）

- [ ] 140k 张图全部可读，`ls data/images | wc -l` 与分片统计一致
- [ ] tag 覆盖率 > 95%，抽查 20 条无明显错标
- [ ] `python scripts/check_data.py` 全部 PASS（不需要人工看图）
- [ ] 单卡冒烟 20 步通过（`--num-steps 20 --save-every 10`）
- [ ] 8 卡 `torchrun` 冒烟 20 步通过，各 rank loss 一致
- [ ] 估算费用与账号余额核对过
- [ ] 确认 `--save-every` 不超磁盘（10 万步 / 2000 = 50 × 0.69 GB ≈ 34 GB）
