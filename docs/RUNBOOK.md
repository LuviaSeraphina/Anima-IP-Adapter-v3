# RUNBOOK —— 给执行 agent 的操作手册

> 目标读者：拿到新账号后直接接手执行的 AI agent。**不需要人类做主观判断**，
> 每一步都有命令、期望输出和失败处理。所有门禁都是可复现的数字。

---

## 0. 环境自检（5 分钟）

```bash
nvidia-smi --query-gpu=name,memory.total --format=csv   # 期望 A100-80GB × N
python -V                                              # 3.10–3.12
df -h . ; df -i .                                      # 空间 + inode（重点看 inode！）
```

网络镜像（大陆节点通常直连 huggingface/github 不通）：

| 用途 | 可用地址 |
| --- | --- |
| GitHub 代码 | `https://ghproxy.net/https://github.com/...` |
| HF 数据集 | `https://aifasthub.com/<repo>/resolve/main/...` |
| 模型权重 | `https://www.modelscope.cn/models/circlestone-labs/Anima/...` |
| pip | PyPI 直连即可 |

**inode 陷阱**：venv 装完 torch 约 17k–38k inode；Home 若只有 102,400 inode，
最多只能放下 ~70k 张图。全量 140k 必须"tar 存盘 + 作业内解压到节点本地"。

---

## 1. 装环境

```bash
bash setup_env.sh
git clone https://github.com/kohya-ss/sd-scripts.git ../sd-scripts
export IPA_SDSCRIPTS=$(cd ../sd-scripts && pwd)
python -c "from library import anima_utils; print('sd-scripts ok')"
```

失败处理：
- `ensurepip is not available` → 用 `virtualenv`（setup_env.sh 已兼容）
- `pip install -r sd-scripts/requirements.txt` 报 `-e .` 找不到项目 → 剔除 `-e .` 后再 `pip install -e ../sd-scripts`

---

## 2. 拉权重

```bash
python scripts/download_weights.py --dest models --siglip siglip2
python scripts/download_tagger.py --repo SmilingWolf/wd-eva02-large-tagger-v3 --dest tagger
```

期望：`models/` 下 3 个 safetensors（4.18 / 1.19 / 0.25 GB），`siglip2/` 有 `model.safetensors`。

---

## 3. 数据 + 自动质检（关键门禁）

```bash
# 3.1 图片（分片按需）
bash scripts/prepare_data.sh --shards 0-13 --dir data

# 3.2 danbooru tag
python scripts/tag.py --dir data/images --out data/tags.jsonl --batch 32

# 3.3 伪配对（同角色、不同画面）
python scripts/build_pseudo_pairs.py --image-dir data/images --tags data/tags.jsonl \
  --out data/pairs.jsonl --stats data/pair_stats.json

# 3.4 自动质检 —— 不过就停，不要开训
python scripts/check_data.py --images data/images --tags data/tags.jsonl \
  --pairs data/pairs.jsonl --stats data/pair_stats.json
```

门禁阈值（`check_data.py` 内置，可用参数覆盖）：

| 指标 | 阈值 | 不过怎么办 |
| --- | --- | --- |
| tag 覆盖率 | ≥ 95% | tagger 有图漏跑 → 重跑（脚本按 id 断点续跑） |
| 每图中位 tag 数 | ≥ 5 | 提高 tagger 阈值下限到 0.3，或换 EVA02-large |
| 配对覆盖率 | ≥ 50% | 放宽 `--hi` 到 0.97 或 `--lo` 到 0.70 |
| 配对 cos 中位数 | 0.86 ± 0.07 | 偏离说明阈值选错，先看 `pair_stats.json` 分布 |
| 配对 cos p05 | ≥ 0.72 | 配对太杂 → 提高 `--lo` |
| 哈希距离最小值 | ≥ 4 | 出现近重复图 → 提高 `--min-hash-dist` |
| 自配对比例 | < 1% | 不允许 ref==tgt |

---

## 4. 冒烟（单卡 20 步）

```bash
python scripts/train_ipa.py --pairs-path data/pairs.jsonl --image-dir data/images \
  --output-dir out/smoke --resolution 512 --batch-size 2 \
  --num-steps 20 --save-every 10 --log-every 1
```

期望：
- 日志出现 `step 1/20 | loss=` … `step 20/20`
- `out/smoke/ipa_step10.safetensors`、`ipa_step20.safetensors` 存在（各约 690 MB）
- loss 从首步到 20 步有下降（首步可能偏高，属正常）

失败处理见 §7。

---

## 5. 多卡冒烟（8 × 1 卡）

```bash
export IPA_SINGLE_GPU=1
torchrun --standalone --nproc_per_node=8 scripts/train_ipa.py \
  --pairs-path data/pairs.jsonl --image-dir data/images \
  --output-dir out/smoke8 --resolution 512 --batch-size 2 \
  --num-steps 20 --save-every 10 --log-every 1
```

期望：
- 8 行 `[rank i/8] dev0=cuda:i dev1=cuda:i`
- 只有 rank0 打印 `step ...`
- 结束时有 `out/smoke8/ipa_step20.safetensors`

---

## 6. 正式训练

**预算充足（8 卡 × ~31 h，约 ¥2,455）**

```bash
export IPA_SINGLE_GPU=1
torchrun --standalone --nproc_per_node=8 scripts/train_ipa.py \
  --pairs-path data/pairs.jsonl --image-dir data/images \
  --output-dir out/stage2 --resolution 512 --batch-size 8 --lr 2e-4 \
  --num-steps 100000 --save-every 2000
```

**预算有限（8 卡 × ~9 h，约 ¥735）**：`--num-steps 30000`。

**Stage 3（可选，+6 h）**

```bash
torchrun --standalone --nproc_per_node=8 scripts/train_ipa.py \
  --pairs-path data/pairs.jsonl --image-dir data/images --output-dir out/stage3 \
  --resolution 1024 --batch-size 2 --lr 5e-5 \
  --init-ipa out/stage2/ipa_step100000.safetensors \
  --num-steps 20000 --save-every 2000
```

**监控规则（自动判断，不要凭感觉）**

| 现象 | 判断 | 动作 |
| --- | --- | --- |
| **`[scales] mean` 不增长** | **注入门控没在学（本次实测 0.0020）** | **停，把初始 scale 提到 0.1~0.3** |
| loss 连续 500 步 > 0.30 | 发散 | 停，检查 lr / 数据 |
| loss 出现 NaN | 数值问题 | 停，降 lr 到 1e-4，检查 bf16 |
| 步速 < 预期 50% | 数据 I/O 瓶颈 | 减少 `--num-workers`，检查 inode/磁盘 |
| 500 步没有新 checkpoint | 存盘失败 | 查磁盘/inode，`save-every` 调大 |
| 显存 OOM | batch 太大 | 降到 `--batch-size 4` |

---

## 7. 故障对照表

| 症状 | 原因 | 处理 |
| --- | --- | --- |
| `TypeError: TransformerEncoderLayer.forward() got an unexpected keyword argument 'memory'` | 用了**未打补丁**的上游 `ip_adapter_siglip.py` | 用本仓库 `scripts/ip_adapter_siglip.py`，或 `git apply patches/*.patch` |
| `mat1 and mat2 shapes cannot be multiplied (…x768 and 1536x1024)` | 同上（resampler 维度 bug） | 同上 |
| `mat1 and mat2 must have the same dtype, but got Float and BFloat16` | 同上（timestep dtype bug） | 同上 |
| `No module named 'networks'` | `IPA_SDSCRIPTS` 没指对 | 设到 sd-scripts 仓库根目录 |
| `ModuleNotFoundError: transformers` | 只装了 torch | `pip install -r requirements.txt` |
| onnxruntime 报 `Require cuDNN 9.* and CUDA 13.*` | ORT 版本太新 | `pip install onnxruntime-gpu==1.22.0`，并把 `venv/.../nvidia/*/lib` 加进 `LD_LIBRARY_PATH` |
| tagger 只有 ~0.1 张/秒 | 回落到 CPU 了 | 同上；确认日志里 `PROVIDERS` 含 CUDA |
| `EDQUOT` / 写入失败 | inode 或空间满 | `df -i`，删 `__pycache__`、`*.pyc`、旧 checkpoint |

---

## 8. 收尾

```bash
python scripts/make_manifest.py                       # 生成 sha256 清单
python scripts/sample_check.py --ipa out/stage2/ipa_step100000.safetensors \
  --ref data/images/<id>.jpg --prompt "1girl, solo, ..." --size 512 --out out/samples/final.png
```

发布：
- **权重不要放 GitHub**（单个 690 MB），上传 HuggingFace
- GitHub 放代码 + `manifest.json` + 采样图
- README 里必须写明：数据来源、caption 来源（tagger 版本）、训练步数、GPU 型号，以及**没有做的消融**

---

## 9. 禁止事项

1. 不要跳过 `check_data.py` 直接开训——配对质量决定这次实验是不是 Stage 2。
2. 不要改损失函数/网络结构来"让 loss 好看"。
3. 不要把 `ref_id == tgt_id` 的配对混进 Stage 2 数据（退化成自重建）。
4. 不要在 `--save-every` 很小的情况下跑长训练（10 万步 / 500 = 138 GB，会撑爆配额）。
5. 不要把本次（2026-12-08）的 checkpoint 当作"作者 v3"对标——它是 mixed caption 的演示权重。
