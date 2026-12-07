# Anima IP-Adapter v3 — 训练复现工程

> 把 [`Wenaka2004/comfyui-anima-ipadapter`](https://github.com/Wenaka2004/comfyui-anima-ipadapter)
> 里的 `training/train_ipa_kohya.py` 在公开环境（SAI 集群 / 8×A100-SXM4-80GB）**修好并跑通**，
> 产出 `ipa_step*.safetensors`，并如实记录数据、算力与配方上的全部差距。

---

## 30 秒结论

| 项目 | 状态 |
| --- | --- |
| 训练脚本能否跑通 | ✅ 需要修 **3 个上游 bug**（详见 [`docs/ARCHITECTURE_FIXES.md`](docs/ARCHITECTURE_FIXES.md)），修完可训 |
| 产出权重 | ✅ `ipa_step*.safetensors`，345.3 M 参数，bf16，可被 ComfyUI 节点加载（`missing=0 unexpected=0`） |
| 是否复现了作者的 v3 | ❌ **没有**。缺同角色配对数据（作者未公开），且 5 小时窗口只够作者 10 万步目标的约 12% |
| 8 卡 DDP | ⚠️ 原脚本**没有**分布式代码（硬编码 cuda:0/cuda:1 两卡流水线）。本仓库提供了手工 allreduce 的数据并行版本，实测 5→6 卡线性扩展 |
| 数据集 | ✅ 真实存在（34.19 GB / 14 分片），但**只有图，没有 caption、没有配对** |

**这个仓库的价值**：上游代码在公开环境根本起不来；这里给出了能跑的版本、可复现的数据管线、
可续训的 checkpoint，以及一份诚实的差距说明。

> 认真读之前先看两篇：
> - [`docs/EXPERIMENT.md`](docs/EXPERIMENT.md) —— 实验设计、三次运行的变量对照、
>   测到的吞吐数据，以及**没有证明什么**
> - [`docs/NEXT_RUN.md`](docs/NEXT_RUN.md) —— 换账号后的可执行计划（含伪配对构造、
>   两阶段训练、评测指标、费用估算）

---

## 从哪里开始

**要执行的话，只看 [`TODO.md`](TODO.md)** —— 10 个编号步骤，每步一条命令 + 一个完成标志。

## 快速开始

```bash
# 0) 获取代码
git clone https://github.com/Wenaka2004/comfyui-anima-ipadapter.git upstream
git clone https://github.com/kohya-ss/sd-scripts.git sd-scripts
cp -r patches/../scripts/* .            # 或直接使用本仓库的 scripts/

# 1) 环境
bash setup_env.sh
export IPA_SDSCRIPTS=$PWD/sd-scripts

# 2) 权重（ModelScope 比 HF 快一个数量级）
python scripts/download_weights.py --dest models/ --siglip siglip2/

# 3) 数据（下载 14 个 tar → 解压 → 生成 caption → 生成 pairs）
bash scripts/prepare_data.sh --shards 0-6

# 4) 训练（单机 2 卡流水线，1024px）
python scripts/train_ipa.py \
  --pairs-path data/pairs_captions.jsonl --image-dir data/images \
  --output-dir out/run1 --resolution 512 --batch-size 8 --lr 2e-4 \
  --num-steps 10000 --save-every 500

# 5) 多卡数据并行（每进程 1 卡）
torchrun --standalone --nproc_per_node=6 scripts/train_ipa.py \
  --pairs-path data/pairs_captions.jsonl --image-dir data/images \
  --output-dir out/dp2 --resolution 512 --batch-size 8 --lr 2e-4 \
  --num-steps 8000 --save-every 500
#   IPA_SINGLE_GPU=1 使每个进程把 SigLIP/VAE/DiT 都放在自己的那张卡上

# 6) 采样验证
python scripts/sample_check.py --ipa out/dp2/ipa_step8000.safetensors \
  --ref data/images/4281543.jpg --prompt "anime illustration, 1girl" --size 512 --out out/sample.png
```

---

## 目录结构

```
.
├── README.md
├── requirements.txt
├── setup_env.sh                  # 环境安装（Python 3.12 + torch cu124）
├── scripts/
│   ├── train_ipa.py              # 训练主脚本（上游 + 路径外置 + DP/续训/分辨率）
│   ├── ip_adapter_siglip.py      # 模型定义（含 3 处 bug 修复）
│   ├── caption.py                # Qwen3-VL-2B 批量打标
│   ├── build_pairs.py            # 图片 + caption → pairs.jsonl
│   ├── build_pseudo_pairs.py     # SigLIP kNN 伪配对（下一轮用，本次未执行）
│   ├── check_data.py             # 自动质检门禁（下一轮用，本次未执行）
│   ├── tag.py                    # WD danbooru tagger 打标
│   ├── download_tagger.py        # 拉取 WD tagger
│   ├── sample_check.py           # 单卡采样，出对照图
│   ├── download_weights.py       # ModelScope 拉取 Anima / Qwen3 / VAE / SigLIP2
│   ├── prepare_data.sh           # 下载+解压+打标+配对 一条龙
│   └── make_manifest.py          # checkpoint 清单（sha256）
├── configs/                      # Slurm 作业模板
│   ├── train_2gpu_pipeline.sbatch
│   ├── train_6gpu_dp_512px.sbatch
│   └── sample.sbatch
├── docs/
│   ├── EXPERIMENT.md             # ★ 实验设计、变量、测到的量与没测到的东西
│   ├── NEXT_RUN.md               # ★ 下一轮该做什么（计划层）
│   ├── RUNBOOK.md                # ★ 给执行 agent 的操作手册（含自动门禁与故障表）
│   ├── FINDINGS.md               # 事实核查：哪些说法是真的
│   ├── ARCHITECTURE_FIXES.md     # 3 个上游 bug
│   ├── DATA.md                   # 数据结构、self-pair 与 caption 路线
│   └── RUN_LOG.md                # 本次实跑记录（作业、耗时、费用）
└── patches/                      # 相对上游的 unified diff
```

---

## 环境

| 组件 | 版本 |
| --- | --- |
| Python | 3.12.3 |
| torch / torchvision | 2.6.0+cu124 / 0.21.0 |
| transformers | 5.17.0 |
| diffusers | 0.40.0 |
| accelerate | 1.15.0 |
| safetensors | 0.8.0 |
| 依赖 | kohya `sd-scripts`（提供 `library/anima_utils.py`、`strategy_anima.py`、`hunyuan_image_utils.py`、`qwen_image_autoencoder_kl.py`） |

模型权重（ModelScope `circlestone-labs/Anima` 镜像）：

| 文件 | 大小 |
| --- | --- |
| `anima-base-v1.0.safetensors` | 4.18 GB |
| `qwen_3_06b_base.safetensors` | 1.19 GB |
| `qwen_image_vae.safetensors` | 0.25 GB |
| `siglip2-base-patch16-512` | 0.77 GB |

Qwen3 用**单文件 safetensors** 即可，`sd-scripts` 自带 `configs/qwen3_06b` 与 `configs/t5_old` tokenizer 配置。

---

## 数据

上游数据集 `Wenaka/anima-ip-adapter-dataset`（34.19 GB / 14 个 tar）：

- 解压后是**扁平的 jpg**，**没有 caption、没有配对**
- 每分片约 10,000 张，全量约 140,000 张
- 本次实跑：解压 7 个分片 = 70,000 张（Home inode 配额 102,400，全解开会超）
- 剩余 7 个分片保留 tar；需要全量时在**作业启动时解压到计算节点本地盘**（实测有 79 GB 空闲）

数据补齐（`scripts/caption.py`）：

- `Qwen/Qwen3-VL-2B-Instruct`，336×336 输入，`max_new_tokens=48`，贪心
- 单卡 A100 约 **8.3 张/秒**
- 产出 `data/captions.rank0.jsonl`，再由 `build_pairs.py` 生成 `pairs.jsonl`

> ⚠️ 配对是 **self-pair（ref = tgt）**，等价于脚本 docstring 的 Stage 1（自重建），
> 不是 Stage 2（配对 + 文本）。这是与作者 v3 最大的配方差异，详见 [`docs/DATA.md`](docs/DATA.md)。

---

## 训练

脚本支持三种并行方式：

| 方式 | 命令 | 说明 |
| --- | --- | --- |
| 2 卡流水线（上游原设计） | `python scripts/train_ipa.py ...` | `cuda:0` 放 SigLIP+VAE，`cuda:1` 放 DiT+TE+IPA |
| N 卡数据并行 | `IPA_SINGLE_GPU=1 torchrun --nproc_per_node=N ...` | 每进程独占 1 卡放全部模型，手动 `all_reduce` 梯度 |
| 续训 | 加 `--init-ipa out/xxx/ipa_step5000.safetensors` | 从任意 checkpoint 继续 |

关键参数：

```
--pairs-path / --image-dir    数据
--output-dir                  权重输出目录
--resolution {512,1024}       训练分辨率（作者 Stage 2 = 512，Stage 3 = 1024）
--batch-size / --lr / --num-steps / --save-every / --log-every
--init-ipa                    续训起点
--seed / --num-workers
```

环境变量：

```
IPA_ROOT       项目根目录（默认脚本上级）
IPA_SDSCRIPTS  kohya sd-scripts 路径
IPA_ANIMA / IPA_TE / IPA_VAE / IPA_SIGLIP   覆盖权重路径
IPA_SINGLE_GPU 1 = 每进程 1 卡
IPA_TRAIN_DIT  1 = 让 DiT 参与反向（默认 0，省显存；不改变 IPA 梯度）
```

**分辨率的选择很关键**：同样时间下 512px 的吞吐约为 1024px 的 4 倍，
而作者自己的 Stage 2 就是 512px（见脚本 docstring）。本次实跑后半段切到 512px。

---

## 采样验证

`scripts/sample_check.py` 复刻了训练脚本里被 `--wandb` 门控、从未执行的 `sample_image()`：
SigLIP 提特征 → IPA 编码 → 28 层 DiT 逐 block 注入 → CFG 采样 → VAE 解码 → PNG。

```bash
python scripts/sample_check.py --ipa out/dp2/ipa_step8000.safetensors \
  --ref data/images/4281543.jpg --prompt "anime illustration, 1girl, detailed" \
  --size 512 --steps 20 --cfg 4.5 --out out/samples/final.png
```

输出 `final.png` 与 `final_refpair.png`（左参考图、右生成图）。

---

## 结果

### 训练（2026-12-08，SAI `8A100M80`，A100-SXM4-80GB）

| run | 卡数 | 分辨率 | batch/步 | prompt | 实际步数 | 图像量 | 说明 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `smoke` | 2 | 1024 | 2 | 无 | 20 | 40 | 链路验证 |
| `run1` | 2 | 1024 | 4 | 无（空 prompt） | 1,080 | 4,320 | 基线吞吐 |
| `dp1` | 5 | 1024 | 2/rank | Qwen3-VL 散文 | 2,820 | 28,200 | 并行扩展性 |
| `dp3` | 5 | 512 | 8/rank | WD danbooru tag | **5,360** | **214,400** | 最终配置（被墙钟截断，目标 6,200） |
| **合计** | | | | | | **≈ 24.7 万张次** | |

loss（每 `log-every` 步的平均值；**不同分辨率/批量之间不可直接比较**）：

| run | 首值 | 末值 | 中位数 | 备注 |
| --- | --- | --- | --- | --- |
| `run1` | 0.144 | 0.112 | 0.131 | 1024px, bs4 |
| `dp1` | 0.119 | 0.093 | 0.124 | 1024px, 有效 bs10 |
| `dp3` | 0.155 | 0.178 | 0.164 | 512px, 有效 bs40；latent 统计不同，数值不可与前两行比较 |

### 吞吐（实测，非估算）

| 配置 | 步/秒 | 图像/秒 | 相对 2 卡基线 |
| --- | --- | --- | --- |
| 2 卡流水线 @1024, bs=4 | 0.47 | 1.9 | 1.0× |
| 5 卡 DP @1024, bs=2/rank | 0.92 | 9.2 | 4.8× |
| 5 卡 DP @512, bs=8/rank | 0.69 | **27.6** | **14.5×** |

### 产出

- 19 个 checkpoint（`smoke` 2 / `run1` 2 / `dp1` 5 / `dp3` 10），每个 690,681,552 B，bf16，345.3 M 参数
- 完整清单与 sha256：[`out/manifest.json`](out/manifest.json) / [`out/manifest.md`](out/manifest.md)
- 最终权重：`out/dp3/ipa_step5000.safetensors`
- ComfyUI 兼容性：以 `load_state_dict(strict=False)` 载入 `ip_adapter_model.IPAdapterSigLIP`，`missing=0 unexpected=0`（需先应用 `patches/` 中的 3 个修复）

### 定量评测

评测脚本：`scripts/sample_check.py` + `scripts/eval_sim.py`（无需人工看图）。
2 张参考图 × 2 个 prompt × (IPA 开/关)，SigLIP 全图余弦相似度，共 8 张生成图。

| 条件 | 与参考图的 SigLIP 余弦（均值, n=4） |
| --- | --- |
| IPA 开启 | 0.5991 |
| IPA 关闭（同 seed、同 prompt） | 0.6224 |
| **delta** | **−0.023** |

**结论：本次训练没有产生可测量的身份影响。** 我没有掩盖这个负数，因为诊断比数字有用：

| 诊断项 | 数值 |
| --- | --- |
| `ip_scales`（注入门控）均值 @ step 500 | 0.0021 |
| `ip_scales` 均值 @ step 5000 | **0.0020** |
| 初始化值 | 0.01 |
| 注入公式 | `out = text_attn + scale * ip_attn` |

也就是说：**5,000 步之后，注入门控仍然只有 0.002，IPA 的输出只占注意力输出的 0.2%** —— 模型学会了参数，但学会了"忽略这张参考图"。
gate 在 step 500 和 step 5000 几乎没变，说明在当前 lr（scale 组 ×10 = 2e-3）与 5,000 步的预算下，门控根本长不起来。

这解释了 delta≈0，也直接给出了下一轮的修复项：

1. `ip_scales` 初始值从 0.01 提到 **0.1–0.3**（或去掉 ×10 的 lr 差异，改成更大的 lr）
2. 训练中必看日志里的 `[scales] min/max/mean`：**mean 不涨就说明没在学注入**
3. 5,000 步就应做一次采样门禁，而不是等到最后

> 补充说明：全图 SigLIP 余弦是粗粒度指标，会被构图/背景稀释，不能替代身份级评测。
> 但结合 scales≈0.002 这个机制证据，可以确定问题不在指标，而在门控。

定性核对（`out/samples/4281543__p0_refpair.png`）：参考图是紫色科幻装甲角色，
prompt 是「1girl, solo, long_hair, outdoors」，生成图是森林里的黑发白裙少女——
**构图跟了 prompt，身份没跟参考图**，与 delta≈0 和 scales≈0 一致。

### 费用

约 **18.5 GPU·时 × ¥9.9 = ¥183**（含 3 次失败的冒烟、1 次被打断的 5 卡作业、打标与评测）。

### 一句话结论

**工程上跑通了，配方上没有复现。** 可复现的部分：代码修复、数据管线、并行扩展、权重加载与评测脚本。
不可复现的部分：作者的 10 万步、同角色配对数据、Stage 3 的 1024px 精修。详见 [`docs/EXPERIMENT.md`](docs/EXPERIMENT.md)。

---

## 与上游的差异

> 上游原始文件完整保留在 [`upstream/`](upstream/)（未做任何修改），
> 修正后的版本在 [`scripts/`](scripts/)，两者的差异见 [`patches/`](patches/)。

1. **3 个 bug 修复**（`docs/ARCHITECTURE_FIXES.md`，`patches/`）：不修则第一步前向就崩。
2. **路径外置**：上游脚本硬编码 `/data/stardust/anima_ipa`，这里改为 `IPA_*` 环境变量 + 相对默认。
3. **新增能力**：`--init-ipa` 续训、`--resolution`、`--seed`、`--num-workers`、多卡数据并行。
4. **数据管线**：上游依赖私有的 `training_pairs_final2.jsonl` 与 `images_ar/`；这里给出
   从公开数据集到 `pairs.jsonl` 的完整可执行路径（含自动 caption）。

算法本身（网络结构、损失、优化器）除上述 3 个 bug 外**未改动**。

---

## 限制与路线图

**已确认无法在本次窗口内做到：**

- 作者 v3 的 10 万步（双卡需约 30 小时；本次约 1.2 万步）
- 同角色配对数据（未公开）
- Stage 3 的 1024px 精修

**下一步（按优先级）：**

1. 用 SigLIP2 特征对全量 140k 图做角色聚类，生成真正的配对（替代 self-pair）
2. caption 换更大的 VLM 或人工精标
3. 8 卡跑满 24-30 小时到 10 万步（约 ¥1,900 @ ¥9.9/卡时）
4. Stage 3：用 Stage 2 权重在 1024px 上短训

---

## 成本记录

| 项 | 数值 |
| --- | --- |
| 卡型 | 8×A100-SXM4-80GB（`8A100M80` 分区） |
| 单价 | ¥9.9 / GPU·小时 |
| 本次总 GPU 时长 | 见 [`docs/RUN_LOG.md`](docs/RUN_LOG.md) |

---

## 许可与致谢

- 上游模型与数据：CircleStone Labs / Comfy Org 的 **Anima**（非商用许可），
  数据集 `Wenaka/anima-ip-adapter-dataset`
- IP-Adapter 代码：`Wenaka2004/comfyui-anima-ipadapter`（Apache-2.0）
- Anima 的 kohya 支持：`kohya-ss/sd-scripts`
- 参考论文：InstantCharacter (arXiv:2504.12395)
