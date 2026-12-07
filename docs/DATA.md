# 数据：真实结构、限制与我们的处理

## 1. 上游数据集里有什么

`Wenaka/anima-ip-adapter-dataset`（34.19 GB，14 个 tar）解压后是**纯图片**：

```
data/images/4279862.jpg
data/images/4279889.jpg
...
```

- 无 caption、无 jsonl、无 ref/tgt 配对
- 每分片 ~10,000 张，全量 ~140,000 张

而 `train_ipa_kohya.py` 需要的是：

```json
{"tgt_id": "4279862", "ref_id": "4279862", "prompt": "..."}
```

即「参考图 + 目标图 + 文本」。**公开数据里缺了后两样。**

## 2. 我们怎么补

> 两条 caption 路线都试过：先跑 Qwen3-VL-2B 生成英文散文，后来换成 **WD danbooru tagger**。
> 原因是 Anima 基座按 danbooru 标签风格训练，散文属于分布外文本，冻结的 DiT 收到散文
> 条件会明显变弱。tagger 还能给出角色名（如 `ushio_(kancolle)`），VLM 给不出。
> 结论：**优先用 tagger**，VLM 只适合补场景描述。

### 2.1 配对

没有同角色配对信息，只能用 **self-pair**（ref = tgt）：脚本 `TrainDataset` 会把
`ref_id` 的**原始字节**送 SigLIP、把 `tgt_id` 编码进 VAE 作为去噪目标。
ref = tgt 时任务退化成「自重建」，等价于脚本 docstring 里写的 **Stage 1 (unpaired)**，
而不是 Stage 2 (paired)。

这是**配方级差异**，不是参数量能弥补的。

### 2.2 caption

用 `Qwen/Qwen3-VL-2B-Instruct`（ModelScope 4.27 GB）离线生成，脚本 `scripts/caption.py`：

- 输入缩放到 336×336，`max_new_tokens=48`，贪心解码
- 单张 A100 约 8.3 张/秒
- prompt：*"Describe this image in one detailed sentence for text-to-image training.
  Mention the subject, hair and eye color, clothing, pose, and background or art style."*

样例：

```
A cute anime-style girl with long dark blue hair and large brown eyes, wearing a black
and white cow-themed outfit with a headband and small black horns, is sitting on the
ground with her arms crossed, looking at the viewer with a slightly surprised
expression, against a simple red circular background.
```

这是**我们自己生成的**标注，不是作者原始 caption，质量上限受 2B VLM 限制。

## 3. 存储现实

Home 配额 **100 GiB / 102,400 inodes**。70,000 张图 = 70,000 inode，
加上 venv（约 17k-38k inode）已接近上限，所以：

- 本次实际只解开 **7 个分片 = 70,000 张**
- 剩余 7 个分片保留为 tar（`data/tars/`，16 GB）
- 要用全量 140,000 张：**tar 放 Home，作业启动时解压到计算节点本地盘**
  （实测节点 `/` 有 79 GB 空闲），不要试图全部解到 Home

## 4. 要做出「真正的」v3 还缺什么

1. **同角色配对数据**（`training_pairs_final2.jsonl` 未公开）。可行的替代：
   用 SigLIP2 特征对 140k 图做角色聚类，同名角色不同场景组 pair。
2. **人工/VLM 精标 caption**（2B 模型只能算 baseline）。
3. **Stage 2 (512px) → Stage 3 (1024px)** 的两段式训练与足够步数（10 万步级）。
